"""Pretrained RT-DETR inference on BDD100K.

Writes the shared prediction file at results/rtdetr/predictions.json.
Boxes are absolute pixels, xyxy, on the original image. Categories are the
eight headline classes in configs/shared.yaml.

Sample run (one validation image per condition, read out of the image zip):

    .venv/bin/python RT-DETR/infer.py --per-condition 1

Full shared list, once Dataset/subsets/shared_val.csv exists
(column: image_id):

    .venv/bin/python RT-DETR/infer.py --manifest Dataset/subsets/shared_val.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
LABELS = REPO / "Dataset/raw/labels_2018/100k/val"
IMAGE_ZIP = REPO / "Dataset/raw/bdd100k_images_100k.zip"
SAMPLE_DIR = REPO / "RT-DETR/samples"
PREDICTIONS = REPO / "results/rtdetr/predictions.json"
EXAMPLES = REPO / "results/rtdetr/examples"
WEIGHTS = REPO / "RT-DETR/weights/rtdetr-l.pt"

HEADLINE = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "train",
    "truck",
    "traffic light",
}
BDD_TO_HEADLINE = {
    "person": "person",
    "bike": "bicycle",
    "car": "car",
    "motor": "motorcycle",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
    "traffic light": "traffic light",
}
CONDITION_ORDER = ("nighttime", "rainy", "clear", "other")


def condition_of(attributes: dict) -> str | None:
    weather = attributes.get("weather")
    timeofday = attributes.get("timeofday")
    if timeofday == "night":
        return "nighttime"
    if weather == "rainy":
        return "rainy"
    if weather == "clear" and timeofday == "daytime":
        return "clear"
    if weather and weather != "undefined" and timeofday and timeofday != "undefined":
        return "other"
    return None


def load_label(path: Path) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text())
    boxes = []
    for obj in data["frames"][0].get("objects", []):
        category = BDD_TO_HEADLINE.get(obj.get("category"))
        box = obj.get("box2d")
        if category is None or box is None:
            continue
        boxes.append(
            {
                "category": category,
                "bbox": [float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])],
            }
        )
    return data.get("attributes", {}), boxes


def collect_validation(per_condition: int | None) -> list[tuple[str, str]]:
    """Every validation image with a condition. per_condition caps each group."""
    chosen: dict[str, list[str]] = {name: [] for name in CONDITION_ORDER}
    manifest_rows = []
    for path in sorted(LABELS.glob("*.json")):
        if per_condition is not None and all(len(ids) >= per_condition for ids in chosen.values()):
            break
        data = json.loads(path.read_text())
        attributes = data.get("attributes", {})
        condition = condition_of(attributes)
        if condition is None:
            continue
        if per_condition is not None and len(chosen[condition]) >= per_condition:
            continue
        image_id = path.stem + ".jpg"
        chosen[condition].append(image_id)
        manifest_rows.append(
            {
                "image_id": image_id,
                "condition": condition,
                "weather": attributes.get("weather", ""),
                "timeofday": attributes.get("timeofday", ""),
            }
        )
    if per_condition is not None:
        missing = [name for name in CONDITION_ORDER if len(chosen[name]) < per_condition]
        if missing:
            raise SystemExit(f"Not enough validation images for: {', '.join(missing)}")
    manifest = REPO / "Dataset/subsets/shared_val.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "condition", "weather", "timeofday"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Wrote {len(manifest_rows)} images to {manifest.relative_to(REPO)}", flush=True)
    return [(row["condition"], row["image_id"]) for row in manifest_rows]


def load_manifest(path: Path) -> list[tuple[str, str]]:
    rows = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "image_id" not in reader.fieldnames:
            raise SystemExit(f"{path} needs an image_id column")
        for row in reader:
            image_id = row["image_id"].strip()
            if not image_id.endswith(".jpg"):
                image_id += ".jpg"
            rows.append((row.get("condition", ""), image_id))
    if not rows:
        raise SystemExit(f"{path} has no images")
    return rows


def extract_image(image_id: str, archive: zipfile.ZipFile) -> Path:
    destination = SAMPLE_DIR / image_id
    if destination.exists():
        return destination
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(archive.read(f"100k/val/{image_id}"))
    return destination


def iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def average_precision(flags: list[tuple[float, bool]], num_ground_truth: int) -> float | None:
    if num_ground_truth == 0:
        return None
    ordered = sorted(flags, key=lambda item: item[0], reverse=True)
    true_positives = 0
    false_positives = 0
    recalls = []
    precisions = []
    for _score, is_match in ordered:
        if is_match:
            true_positives += 1
        else:
            false_positives += 1
        recalls.append(true_positives / num_ground_truth)
        precisions.append(true_positives / (true_positives + false_positives))
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    score = 0.0
    for point in range(101):
        target = point / 100
        precision = 0.0
        for recall, prec in zip(recalls, precisions):
            if recall >= target:
                precision = prec
                break
        score += precision
    return score / 101


def detection_flags(predictions: list[dict], ground_truth: list[dict], iou_threshold: float) -> tuple[dict[str, list[tuple[float, bool]]], dict[str, int]]:
    by_class_pred: dict[str, list[dict]] = {}
    by_class_gt: dict[str, list[dict]] = {}
    for pred in predictions:
        by_class_pred.setdefault(pred["category"], []).append(pred)
    for gt in ground_truth:
        by_class_gt.setdefault(gt["category"], []).append(gt)
    flags: dict[str, list[tuple[float, bool]]] = {}
    counts = {category: len(boxes) for category, boxes in by_class_gt.items()}
    for category in set(by_class_pred) | set(by_class_gt):
        preds = sorted(by_class_pred.get(category, []), key=lambda item: item["score"], reverse=True)
        gts = by_class_gt.get(category, [])
        used: set[int] = set()
        category_flags = []
        for pred in preds:
            best_iou = iou_threshold
            best_gt = None
            for gt_index, gt in enumerate(gts):
                if gt_index in used:
                    continue
                overlap = iou(pred["bbox"], gt["bbox"])
                if overlap >= best_iou:
                    best_iou = overlap
                    best_gt = gt_index
            if best_gt is not None:
                used.add(best_gt)
            category_flags.append((pred["score"], best_gt is not None))
        flags[category] = category_flags
    return flags, counts


def mean_average_precision(records: list[dict]) -> dict[str, float | None]:
    thresholds = [round(0.5 + 0.05 * index, 2) for index in range(10)]
    cached = []
    for record in records:
        by_threshold = {}
        for threshold in thresholds:
            by_threshold[threshold] = detection_flags(record["predictions"], record["ground_truth"], threshold)
        cached.append((record["condition"], by_threshold))

    def score(rows: list[tuple]) -> dict[str, float | None]:
        per_class = []
        per_class_50 = []
        class_50 = {}
        for category in sorted(HEADLINE):
            class_aps = []
            for threshold in thresholds:
                flags = []
                num_ground_truth = 0
                for _condition, by_threshold in rows:
                    category_flags, counts = by_threshold[threshold]
                    flags.extend(category_flags.get(category, []))
                    num_ground_truth += counts.get(category, 0)
                value = average_precision(flags, num_ground_truth)
                if value is not None:
                    class_aps.append(value)
            if class_aps:
                per_class.append(sum(class_aps) / len(class_aps))
                per_class_50.append(class_aps[0])
                class_50[category] = round(class_aps[0], 4)
        if not per_class:
            return {"mAP": None, "mAP50": None, "AP50_per_class": {}}
        return {
            "mAP": round(sum(per_class) / len(per_class), 4),
            "mAP50": round(sum(per_class_50) / len(per_class_50), 4),
            "AP50_per_class": class_50,
        }

    overall = score(cached)
    by_condition = {name: score([row for row in cached if row[0] == name]) for name in CONDITION_ORDER}
    overall["by_condition"] = {name: {"mAP": values["mAP"], "mAP50": values["mAP50"]} for name, values in by_condition.items()}
    return overall


def match(predictions: list[dict], ground_truth: list[dict], min_score: float) -> tuple[int, int, int, set[int], set[int]]:
    candidates = [i for i, pred in enumerate(predictions) if pred["score"] >= min_score]
    candidates.sort(key=lambda i: predictions[i]["score"], reverse=True)
    used_gt: set[int] = set()
    matched_pred: set[int] = set()
    for pred_index in candidates:
        pred = predictions[pred_index]
        best_iou = 0.5
        best_gt = None
        for gt_index, gt in enumerate(ground_truth):
            if gt_index in used_gt or gt["category"] != pred["category"]:
                continue
            score = iou(pred["bbox"], gt["bbox"])
            if score >= best_iou:
                best_iou = score
                best_gt = gt_index
        if best_gt is not None:
            used_gt.add(best_gt)
            matched_pred.add(pred_index)
    true_positives = len(matched_pred)
    false_positives = len(candidates) - true_positives
    false_negatives = len(ground_truth) - true_positives
    return true_positives, false_positives, false_negatives, matched_pred, used_gt


def draw_example(
    image_path: Path,
    predictions: list[dict],
    ground_truth: list[dict],
    matched_pred: set[int],
    used_gt: set[int],
    destination: Path,
    title: str,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for index, gt in enumerate(ground_truth):
        color = (40, 180, 70) if index in used_gt else (230, 160, 20)
        draw.rectangle(gt["bbox"], outline=color, width=3)
        draw.text((gt["bbox"][0], max(0, gt["bbox"][1] - 12)), f"gt {gt['category']}", fill=color)
    for index, pred in enumerate(predictions):
        if pred["score"] < 0.25:
            continue
        color = (30, 120, 255) if index in matched_pred else (220, 40, 40)
        draw.rectangle(pred["bbox"], outline=color, width=2)
        label = f"{pred['category']} {pred['score']:.2f}"
        draw.text((pred["bbox"][0], pred["bbox"][1]), label, fill=color)
    draw.rectangle((0, 0, image.width, 18), fill=(0, 0, 0))
    draw.text((4, 2), title, fill=(255, 255, 255))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=90)


def choose_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run(items: list[tuple[str, str]], warmup: int) -> None:
    from ultralytics import RTDETR

    device = choose_device()
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    model = RTDETR(str(WEIGHTS) if WEIGHTS.exists() else "rtdetr-l.pt")

    for kind in ("failures", "successes"):
        folder = EXAMPLES / kind
        if folder.exists():
            shutil.rmtree(folder)

    paths = []
    meta = []
    print(f"Extracting {len(items)} images", flush=True)
    with zipfile.ZipFile(IMAGE_ZIP) as archive:
        for index, (condition, image_id) in enumerate(items, start=1):
            image_path = extract_image(image_id, archive)
            label_path = LABELS / f"{Path(image_id).stem}.json"
            attributes, ground_truth = load_label(label_path)
            if not condition:
                condition = condition_of(attributes) or "unknown"
            paths.append(image_path)
            meta.append((condition, image_id, ground_truth))
            if index % 200 == 0:
                print(f"extracted {index}/{len(items)}", flush=True)

    for _ in range(warmup):
        model.predict(source=str(paths[0]), imgsz=640, conf=0.001, device=device, verbose=False)

    images_out = []
    records = []
    totals = {"tp": 0, "fp": 0, "fn": 0}
    by_condition: dict[str, dict[str, int]] = {}
    failures = []
    successes = []
    example_counts = {name: {"failures": 0, "successes": 0} for name in CONDITION_ORDER}

    for image_path, (condition, image_id, ground_truth) in zip(paths, meta):
        started = time.perf_counter()
        result = model.predict(source=str(image_path), imgsz=640, conf=0.001, device=device, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - started) * 1000
        inference_ms = float(result.speed.get("inference", elapsed_ms))
        predictions = []
        for box in result.boxes:
            category = result.names[int(box.cls)]
            if category not in HEADLINE:
                continue
            predictions.append(
                {
                    "category": category,
                    "bbox": [round(value, 2) for value in box.xyxy[0].tolist()],
                    "score": round(float(box.conf), 4),
                }
            )
        true_positives, false_positives, false_negatives, matched_pred, used_gt = match(
            predictions, ground_truth, 0.25
        )
        totals["tp"] += true_positives
        totals["fp"] += false_positives
        totals["fn"] += false_negatives
        bucket = by_condition.setdefault(condition, {"tp": 0, "fp": 0, "fn": 0, "images": 0})
        bucket["tp"] += true_positives
        bucket["fp"] += false_positives
        bucket["fn"] += false_negatives
        bucket["images"] += 1
        title = f"{condition}  tp={true_positives} fp={false_positives} fn={false_negatives}"
        kind = "failures" if false_positives or false_negatives else "successes"
        counts = example_counts.setdefault(condition, {"failures": 0, "successes": 0})
        limit = 2 if kind == "failures" else 1
        if counts[kind] < limit:
            destination = EXAMPLES / kind / f"{condition}_{image_id}"
            draw_example(image_path, predictions, ground_truth, matched_pred, used_gt, destination, title)
            (failures if kind == "failures" else successes).append(str(destination.relative_to(REPO)))
            counts[kind] += 1
        records.append({"condition": condition, "predictions": predictions, "ground_truth": ground_truth})
        images_out.append(
            {
                "image_id": image_id,
                "inference_ms": round(inference_ms, 2),
                "predictions": predictions,
            }
        )
        done = len(images_out)
        if done % 200 == 0:
            print(f"{done}/{len(paths)} images", flush=True)

    payload = {
        "model": "rtdetr",
        "weights": "rtdetr-l.pt",
        "input_size": 640,
        "device": device,
        "images": images_out,
    }
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.write_text(json.dumps(payload, indent=2))

    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    print("Scoring mAP", flush=True)
    detection_scores = mean_average_precision(records)
    for name, bucket in by_condition.items():
        bucket["precision"] = round(bucket["tp"] / (bucket["tp"] + bucket["fp"]), 4) if bucket["tp"] + bucket["fp"] else 0.0
        bucket["recall"] = round(bucket["tp"] / (bucket["tp"] + bucket["fn"]), 4) if bucket["tp"] + bucket["fn"] else 0.0
        bucket["mAP"] = detection_scores["by_condition"][name]["mAP"]
        bucket["mAP50"] = detection_scores["by_condition"][name]["mAP50"]
    summary = {
        "images": len(images_out),
        "device": device,
        "input_size": 640,
        "confidence": 0.25,
        "iou": 0.5,
        "mAP": detection_scores["mAP"],
        "mAP50": detection_scores["mAP50"],
        "AP50_per_class": detection_scores["AP50_per_class"],
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "tp": totals["tp"],
        "fp": totals["fp"],
        "fn": totals["fn"],
        "mean_inference_ms": round(sum(item["inference_ms"] for item in images_out) / len(images_out), 2),
        "by_condition": by_condition,
        "successes": successes,
        "failures": failures,
        "predictions": str(PREDICTIONS.relative_to(REPO)),
    }
    summary_path = PREDICTIONS.with_name("summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pretrained RT-DETR on BDD100K images.")
    parser.add_argument("--manifest", type=Path, help="CSV with an image_id column")
    parser.add_argument(
        "--per-condition",
        type=int,
        default=1,
        help="Cap images per condition. 0 uses every validation image with a condition.",
    )
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if not LABELS.is_dir():
        raise SystemExit(f"Missing labels: {LABELS}")
    if not IMAGE_ZIP.is_file():
        raise SystemExit(f"Missing image archive: {IMAGE_ZIP}")
    if args.manifest:
        items = load_manifest(args.manifest)
    else:
        items = collect_validation(args.per_condition or None)
    run(items, args.warmup)


if __name__ == "__main__":
    main()
