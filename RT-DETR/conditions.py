"""Snow comparison and per-condition confusion matrices for RT-DETR.

Night, clear, and rain stay the 400-image groups already scored in
results/rtdetr/predictions.json. Snow is a new group: weather is snowy and
time of day is not night, so a frame is not counted in both night and snow.
Snowy nights stay in night. The 400 snow images are sampled with seed 535
from the validation labels and written to Dataset/subsets/snow_val.csv.
shared_val.csv is not rewritten.

Ground truth is joined back onto each prediction. A detection confusion
matrix is class-agnostic: the highest-scoring box claims the unmatched
ground-truth box with the best IoU at or above 0.5. Predictions below 0.25
are ignored, matching the precision and recall cutoff.
"""

from __future__ import annotations

import csv
import json
import random
import time
import zipfile
from pathlib import Path

import infer

REPO = infer.REPO
CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "train",
    "truck",
    "traffic light",
]
ROWS = CLASSES + ["false alarm"]
COLS = CLASSES + ["missed"]
COMPARISON = (
    ("night", "nighttime"),
    ("clear", "clear"),
    ("rain", "rainy"),
)
SNOW_MANIFEST = REPO / "Dataset/subsets/snow_val.csv"
CONFUSION_DIR = REPO / "results/rtdetr/confusion"
GROUND_TRUTH = REPO / "results/rtdetr/ground_truth.json"
SNOW_DIR = REPO / "results/rtdetr/snow"
COMPARISON_PATH = REPO / "results/rtdetr/condition_comparison.json"
IOU_THRESHOLD = 0.5
SCORE_THRESHOLD = 0.25


def empty_matrix() -> dict[str, dict[str, int]]:
    return {row: {col: 0 for col in COLS} for row in ROWS}


def link_image(predictions: list[dict], ground_truth: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    """Class-agnostic matches plus the boxes each side did not claim."""
    matrix = empty_matrix()
    order = [index for index, pred in enumerate(predictions) if pred["score"] >= SCORE_THRESHOLD]
    order.sort(key=lambda index: predictions[index]["score"], reverse=True)
    used_gt: set[int] = set()
    matched_pred: dict[int, tuple[int, float]] = {}
    for pred_index in order:
        pred = predictions[pred_index]
        best_iou = IOU_THRESHOLD
        best_gt = None
        for gt_index, gt in enumerate(ground_truth):
            if gt_index in used_gt:
                continue
            overlap = infer.iou(pred["bbox"], gt["bbox"])
            if overlap >= best_iou:
                best_iou = overlap
                best_gt = gt_index
        if best_gt is None:
            matrix["false alarm"][pred["category"]] += 1
            continue
        used_gt.add(best_gt)
        matched_pred[pred_index] = (best_gt, best_iou)
        matrix[ground_truth[best_gt]["category"]][pred["category"]] += 1
    linked_gt = []
    for gt_index, gt in enumerate(ground_truth):
        match = next(
            (
                {"index": pred_index, "iou": round(overlap, 4), **predictions[pred_index]}
                for pred_index, (claimed, overlap) in matched_pred.items()
                if claimed == gt_index
            ),
            None,
        )
        if match is None:
            matrix[gt["category"]]["missed"] += 1
        linked_gt.append({**gt, "matched_prediction": match})
    false_alarms = [
        {"index": index, **predictions[index]}
        for index in order
        if index not in matched_pred
    ]
    return matrix, linked_gt, false_alarms


def add_matrix(total: dict[str, dict[str, int]], part: dict[str, dict[str, int]]) -> None:
    for row in ROWS:
        for col in COLS:
            total[row][col] += part[row][col]


def write_matrix(path: Path, matrix: dict[str, dict[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ground_truth"] + COLS)
        for row in ROWS:
            writer.writerow([row] + [matrix[row][col] for col in COLS])


def load_predictions(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text())
    return {image["image_id"]: image for image in payload["images"]}


def load_shared() -> list[dict]:
    with (REPO / "Dataset/subsets/shared_val.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def sample_snow() -> list[dict]:
    pool = []
    for path in sorted(infer.LABELS.glob("*.json")):
        attributes = json.loads(path.read_text()).get("attributes", {})
        weather = attributes.get("weather")
        timeofday = attributes.get("timeofday")
        if weather != "snowy" or timeofday in (None, "", "undefined", "night"):
            continue
        pool.append(
            {
                "image_id": path.stem + ".jpg",
                "condition": "snow",
                "weather": weather,
                "timeofday": timeofday,
            }
        )
    if len(pool) < 400:
        raise SystemExit(f"Only {len(pool)} non-night snowy validation images")
    chosen = random.Random(535).sample(pool, 400)
    chosen.sort(key=lambda row: row["image_id"])
    SNOW_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with SNOW_MANIFEST.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "condition", "weather", "timeofday"])
        writer.writeheader()
        writer.writerows(chosen)
    return chosen


def predict_missing(image_ids: list[str]) -> dict[str, dict]:
    if not image_ids:
        return {}
    from ultralytics import RTDETR

    device = infer.choose_device()
    model = RTDETR(str(infer.WEIGHTS) if infer.WEIGHTS.exists() else "rtdetr-l.pt")
    found = {}
    print(f"Extracting {len(image_ids)} snow images", flush=True)
    with zipfile.ZipFile(infer.IMAGE_ZIP) as archive:
        paths = [infer.extract_image(image_id, archive) for image_id in image_ids]
    for _ in range(20):
        model.predict(source=str(paths[0]), imgsz=640, conf=0.001, device=device, verbose=False)
    for index, (image_id, image_path) in enumerate(zip(image_ids, paths), start=1):
        started = time.perf_counter()
        result = model.predict(source=str(image_path), imgsz=640, conf=0.001, device=device, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - started) * 1000
        predictions = []
        for box in result.boxes:
            category = result.names[int(box.cls)]
            if category not in infer.HEADLINE:
                continue
            predictions.append(
                {
                    "category": category,
                    "bbox": [round(value, 2) for value in box.xyxy[0].tolist()],
                    "score": round(float(box.conf), 4),
                }
            )
        found[image_id] = {
            "image_id": image_id,
            "inference_ms": round(float(result.speed.get("inference", elapsed_ms)), 2),
            "predictions": predictions,
        }
        if index % 50 == 0:
            print(f"snow {index}/{len(image_ids)}", flush=True)
    return found


def prf(predictions: list[dict], ground_truth: list[dict]) -> tuple[int, int, int]:
    true_positives, false_positives, false_negatives, _, _ = infer.match(
        predictions, ground_truth, SCORE_THRESHOLD
    )
    return true_positives, false_positives, false_negatives


def rates(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def score_group(records: list[dict]) -> dict:
    detection = infer.mean_average_precision(records)
    tp = fp = fn = 0
    for record in records:
        a, b, c = prf(record["predictions"], record["ground_truth"])
        tp += a
        fp += b
        fn += c
    return {
        "images": len(records),
        "mAP": detection["mAP"],
        "mAP50": detection["mAP50"],
        **rates(tp, fp, fn),
    }


def main() -> None:
    shared = load_shared()
    predicted = load_predictions(infer.PREDICTIONS)
    missing = [row["image_id"] for row in shared if row["image_id"] not in predicted]
    if missing:
        raise SystemExit(f"{len(missing)} shared images have no prediction")

    matrices = {condition: empty_matrix() for _, condition in COMPARISON}
    matrices["other"] = empty_matrix()
    linked_images = []
    grouped: dict[str, list[dict]] = {condition: [] for _, condition in COMPARISON}
    grouped["other"] = []
    snowy_inside = {"nighttime": 0, "other": 0}

    for row in shared:
        attributes, ground_truth = infer.load_label(infer.LABELS / f"{Path(row['image_id']).stem}.json")
        image = predicted[row["image_id"]]
        matrix, linked_gt, false_alarms = link_image(image["predictions"], ground_truth)
        condition = row["condition"]
        if condition not in matrices:
            raise SystemExit(f"Unexpected condition {condition}")
        add_matrix(matrices[condition], matrix)
        if row["weather"] == "snowy":
            snowy_inside[condition] = snowy_inside.get(condition, 0) + 1
        grouped[condition].append(
            {
                "condition": condition,
                "predictions": image["predictions"],
                "ground_truth": ground_truth,
            }
        )
        linked_images.append(
            {
                "image_id": row["image_id"],
                "condition": condition,
                "weather": row["weather"] or attributes.get("weather", ""),
                "timeofday": row["timeofday"] or attributes.get("timeofday", ""),
                "ground_truth": linked_gt,
                "false_alarms": false_alarms,
            }
        )

    GROUND_TRUTH.write_text(
        json.dumps(
            {
                "join": "results/rtdetr/predictions.json on image_id",
                "iou": IOU_THRESHOLD,
                "confidence": SCORE_THRESHOLD,
                "assignment": "greedy by score, class-agnostic",
                "images": linked_images,
            },
            indent=2,
        )
    )

    name_for = {condition: name for name, condition in COMPARISON}
    name_for["other"] = "other"
    for condition, matrix in matrices.items():
        write_matrix(CONFUSION_DIR / f"{name_for[condition]}.csv", matrix)

    snow_rows = sample_snow()
    reused = [row["image_id"] for row in snow_rows if row["image_id"] in predicted]
    fresh = predict_missing([row["image_id"] for row in snow_rows if row["image_id"] not in predicted])
    snow_images = []
    snow_linked = []
    snow_matrix = empty_matrix()
    snow_records = []
    for row in snow_rows:
        image = predicted.get(row["image_id"]) or fresh[row["image_id"]]
        _, ground_truth = infer.load_label(infer.LABELS / f"{Path(row['image_id']).stem}.json")
        matrix, linked_gt, false_alarms = link_image(image["predictions"], ground_truth)
        add_matrix(snow_matrix, matrix)
        snow_records.append(
            {"condition": "snow", "predictions": image["predictions"], "ground_truth": ground_truth}
        )
        snow_images.append(image)
        snow_linked.append(
            {
                "image_id": row["image_id"],
                "condition": "snow",
                "weather": row["weather"],
                "timeofday": row["timeofday"],
                "ground_truth": linked_gt,
                "false_alarms": false_alarms,
            }
        )

    SNOW_DIR.mkdir(parents=True, exist_ok=True)
    (SNOW_DIR / "predictions.json").write_text(
        json.dumps(
            {
                "model": "rtdetr",
                "weights": "rtdetr-l.pt",
                "input_size": 640,
                "images": snow_images,
            },
            indent=2,
        )
    )
    (SNOW_DIR / "ground_truth.json").write_text(
        json.dumps(
            {
                "join": "results/rtdetr/snow/predictions.json on image_id",
                "iou": IOU_THRESHOLD,
                "confidence": SCORE_THRESHOLD,
                "assignment": "greedy by score, class-agnostic",
                "images": snow_linked,
            },
            indent=2,
        )
    )
    write_matrix(CONFUSION_DIR / "snow.csv", snow_matrix)
    snow_score = score_group(snow_records)
    (SNOW_DIR / "summary.json").write_text(json.dumps(snow_score, indent=2))

    comparison = {
        "confidence": SCORE_THRESHOLD,
        "iou": IOU_THRESHOLD,
        "snow_rule": "weather snowy and timeofday not night. Snowy nights stay in night.",
        "snow_reused_from_shared_predictions": len(reused),
        "snowy_images_inside_shared_1600": snowy_inside,
        "conditions": {},
    }
    for name, condition in COMPARISON:
        comparison["conditions"][name] = score_group(grouped[condition])
    comparison["conditions"]["snow"] = snow_score
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
