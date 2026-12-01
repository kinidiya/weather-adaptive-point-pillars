"""Pretrained Faster R-CNN inference on BDD100K.

Writes the shared prediction file at results/faster_rcnn/predictions.json and
the scores at results/faster_rcnn/summary.json. Boxes are absolute pixels,
xyxy, on the original image. Categories are the eight headline classes in
configs/shared.yaml.

Model: torchvision Faster R-CNN, ResNet-50-FPN v2, COCO weights
(COCO box mAP 46.7). --variant v1 runs the original ResNet-50-FPN (37.0).
Input size is torchvision's default for these weights: shorter side 800,
longer side capped at 1333, so a 1280x720 BDD frame runs at about 1333x750.

Scoring reuses the functions in RT-DETR/infer.py (matching, 101-point AP,
precision and recall at IoU 0.5 and confidence 0.25), so both tracks are
scored by the same code until shared/eval exists.

Images are read from Dataset/raw/bdd100k_images_100k.zip when it is present,
otherwise from Dataset/raw/images/100k/val/ (see fetch_images.py).

Sample run (first 8 images of the shared list):

    python "Faster R-CNN/infer.py" --limit 8

Full shared list:

    python "Faster R-CNN/infer.py"

Snow list, written beside the main results instead of over them:

    python "Faster R-CNN/infer.py" --manifest Dataset/subsets/snow_val.csv --out-dir results/faster_rcnn/snow
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "Dataset/subsets/shared_val.csv"
IMAGE_ZIP = REPO / "Dataset/raw/bdd100k_images_100k.zip"
IMAGE_DIR = REPO / "Dataset/raw/images/100k/val"
PREDICTIONS = REPO / "results/faster_rcnn/predictions.json"
EXAMPLES = REPO / "results/faster_rcnn/examples"


def load_shared_scoring():
    """Import the RT-DETR track's label loading and scoring functions."""
    path = REPO / "RT-DETR/infer.py"
    spec = importlib.util.spec_from_file_location("rtdetr_infer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


shared = load_shared_scoring()
HEADLINE = shared.HEADLINE
CONDITION_ORDER = shared.CONDITION_ORDER


class ImageSource:
    """Reads validation images from the BDD zip or from an extracted folder."""

    def __init__(self) -> None:
        self.archive = zipfile.ZipFile(IMAGE_ZIP) if IMAGE_ZIP.is_file() else None
        if self.archive is None and not IMAGE_DIR.is_dir():
            raise SystemExit(f"Need {IMAGE_ZIP} or {IMAGE_DIR} (run Faster R-CNN/fetch_images.py)")

    def open(self, image_id: str):
        from PIL import Image
        import io

        if self.archive is not None:
            return Image.open(io.BytesIO(self.archive.read(f"100k/val/{image_id}"))).convert("RGB")
        return Image.open(IMAGE_DIR / image_id).convert("RGB")

    def path_for_drawing(self, image_id: str, scratch: Path) -> Path:
        if self.archive is None:
            return IMAGE_DIR / image_id
        scratch.mkdir(parents=True, exist_ok=True)
        destination = scratch / image_id
        if not destination.exists():
            destination.write_bytes(self.archive.read(f"100k/val/{image_id}"))
        return destination


def choose_device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def build_model(variant: str, device: str):
    from torchvision.models import detection

    if variant == "v2":
        weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        builder = detection.fasterrcnn_resnet50_fpn_v2
    else:
        weights = detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        builder = detection.fasterrcnn_resnet50_fpn
    # Low score floor and 300 boxes per image so mAP sees the full ranked list,
    # matching RT-DETR's conf=0.001 and 300 queries.
    model = builder(weights=weights, box_score_thresh=0.001, box_detections_per_img=300)
    model.eval().to(device)
    return model, weights, list(weights.meta["categories"])


def run(items: list[tuple[str, str]], variant: str, device: str, warmup: int) -> None:
    import torch
    from torchvision.transforms.functional import pil_to_tensor

    model, weights, categories = build_model(variant, device)
    min_size = int(model.transform.min_size[0])
    max_size = int(model.transform.max_size)
    source = ImageSource()
    scratch = REPO / "Faster R-CNN/samples"

    for kind in ("failures", "successes"):
        folder = EXAMPLES / kind
        if folder.exists():
            shutil.rmtree(folder)

    def to_input(image) -> "torch.Tensor":
        return (pil_to_tensor(image).float() / 255.0).to(device)

    with torch.inference_mode():
        first = to_input(source.open(items[0][1]))
        for _ in range(warmup):
            model([first])
        synchronize(device)

    images_out = []
    records = []
    totals = {"tp": 0, "fp": 0, "fn": 0}
    by_condition: dict[str, dict[str, int]] = {}
    failures = []
    successes = []
    example_counts = {name: {"failures": 0, "successes": 0} for name in CONDITION_ORDER}
    labels_dir = shared.LABELS

    for index, (condition, image_id) in enumerate(items, start=1):
        attributes, ground_truth = shared.load_label(labels_dir / f"{Path(image_id).stem}.json")
        if not condition:
            condition = shared.condition_of(attributes) or "unknown"
        tensor = to_input(source.open(image_id))
        with torch.inference_mode():
            synchronize(device)
            started = time.perf_counter()
            output = model([tensor])[0]
            synchronize(device)
            inference_ms = (time.perf_counter() - started) * 1000

        boxes = output["boxes"].cpu().tolist()
        labels = output["labels"].cpu().tolist()
        scores = output["scores"].cpu().tolist()
        predictions = []
        for box, label, score in zip(boxes, labels, scores):
            category = categories[label]
            if category not in HEADLINE:
                continue
            predictions.append(
                {
                    "category": category,
                    "bbox": [round(value, 2) for value in box],
                    "score": round(float(score), 4),
                }
            )

        true_positives, false_positives, false_negatives, matched_pred, used_gt = shared.match(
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

        kind = "failures" if false_positives or false_negatives else "successes"
        counts = example_counts.setdefault(condition, {"failures": 0, "successes": 0})
        limit = 2 if kind == "failures" else 1
        if counts[kind] < limit:
            destination = EXAMPLES / kind / f"{condition}_{image_id}"
            title = f"faster_rcnn {condition}  tp={true_positives} fp={false_positives} fn={false_negatives}"
            shared.draw_example(
                source.path_for_drawing(image_id, scratch),
                predictions,
                ground_truth,
                matched_pred,
                used_gt,
                destination,
                title,
            )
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
        if index % 100 == 0:
            mean_ms = sum(item["inference_ms"] for item in images_out) / len(images_out)
            print(f"{index}/{len(items)} images, {mean_ms:.1f} ms/img", flush=True)

    input_size = {"min_side": min_size, "max_side": max_size}
    weights_name = f"torchvision {weights.__class__.__name__}.{weights.name}"
    payload = {
        "model": "faster_rcnn",
        "weights": weights_name,
        "input_size": input_size,
        "device": device,
        "images": images_out,
    }
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.write_text(json.dumps(payload, indent=2))

    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    print("Scoring mAP", flush=True)
    detection_scores = shared.mean_average_precision(records)
    for name, bucket in by_condition.items():
        bucket["precision"] = round(bucket["tp"] / (bucket["tp"] + bucket["fp"]), 4) if bucket["tp"] + bucket["fp"] else 0.0
        bucket["recall"] = round(bucket["tp"] / (bucket["tp"] + bucket["fn"]), 4) if bucket["tp"] + bucket["fn"] else 0.0
        bucket["mAP"] = detection_scores["by_condition"].get(name, {}).get("mAP")
        bucket["mAP50"] = detection_scores["by_condition"].get(name, {}).get("mAP50")
    by_condition_ms: dict[str, list[float]] = {}
    for (condition, _image_id), item in zip(items, images_out):
        by_condition_ms.setdefault(condition, []).append(item["inference_ms"])
    for name, values in by_condition_ms.items():
        if name in by_condition:
            by_condition[name]["mean_inference_ms"] = round(sum(values) / len(values), 2)

    summary = {
        "images": len(images_out),
        "model": "faster_rcnn",
        "weights": weights_name,
        "device": device,
        "input_size": input_size,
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
        "timing_note": "full model forward at batch size 1 (resize, backbone, RPN, ROI heads, NMS), after warmup",
        "by_condition": by_condition,
        "successes": successes,
        "failures": failures,
        "predictions": str(PREDICTIONS.relative_to(REPO)),
    }
    summary_path = PREDICTIONS.with_name("summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in ("mAP", "mAP50", "precision", "recall", "mean_inference_ms")}, indent=2))
    for name in CONDITION_ORDER:
        if name in by_condition:
            row = by_condition[name]
            print(f"{name:10s} mAP {row['mAP']}  mAP50 {row['mAP50']}  P {row['precision']}  R {row['recall']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pretrained Faster R-CNN on BDD100K images.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="CSV with an image_id column")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N images, for a smoke test")
    parser.add_argument("--variant", choices=("v2", "v1"), default="v2")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Folder for predictions.json, summary.json and examples/ (default results/faster_rcnn)",
    )
    args = parser.parse_args()
    if args.out_dir:
        global PREDICTIONS, EXAMPLES
        out_dir = args.out_dir if args.out_dir.is_absolute() else REPO / args.out_dir
        PREDICTIONS = out_dir / "predictions.json"
        EXAMPLES = out_dir / "examples"
    if not shared.LABELS.is_dir():
        raise SystemExit(f"Missing labels: {shared.LABELS}")
    items = shared.load_manifest(args.manifest)
    if args.limit:
        items = items[: args.limit]
    device = choose_device(args.device)
    print(f"{len(items)} images, Faster R-CNN {args.variant} on {device}", flush=True)
    run(items, args.variant, device, args.warmup)


if __name__ == "__main__":
    main()
