"""Team-format files for the fine-tuned Faster R-CNN (results/faster_rcnn_finetuned/).

The fine-tuned run (frcnn_deliverables/) writes predictions.json for all 10,000 val
images. This script adds the files every other track ships, built with the same
code as "Faster R-CNN/conditions.py" and RT-DETR/conditions.py, so the fine-tuned
model drops into the team comparison and the adaptive work unchanged:

    results/faster_rcnn_finetuned/ground_truth.json        all 10,000 val images: condition,
        weather, timeofday, in_shared_1600, in_snow_400, every labeled object with the
        prediction it matched (or null), and the false alarms
    results/faster_rcnn_finetuned/predictions_lowconf.json  shared 1,600 + snow 400, headline classes,
        every box down to 0.001 (what the other tracks' predictions.json hold; for mAP and threshold sweeps)
    results/faster_rcnn_finetuned/summary.json             shared 1,600 list, like results/rtdetr/
    results/faster_rcnn_finetuned/condition_comparison.json  night/clear/rain/other + snow 400
    results/faster_rcnn_finetuned/confusion/{night,clear,rain,other,snow}.csv

Ground truth comes from the per-image label files in Dataset/raw/labels_2018/100k/val
through RT-DETR/infer.py's load_label, so boxes and class names match the other tracks.
Only the 8 headline classes are linked and scored; rider and traffic sign stay in
predictions.json but are left out here, as in every other track.

    python "Faster R-CNN/finetuned_team_files.py"
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import importlib.util
import os

HERE = Path(__file__).resolve().parent
# load "Faster R-CNN/conditions.py" under another name: it imports RT-DETR's conditions.py as "conditions"
_spec = importlib.util.spec_from_file_location("frcnn_conditions", HERE / "conditions.py")
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)

rt, infer = fr.rt, fr.infer
REPO = fr.REPO
# FRCNN_OUT / FRCNN_EVAL point the script at another run (e.g. a later continuation) without touching the deliverable
OUT = REPO / os.environ.get("FRCNN_OUT", "results/faster_rcnn_finetuned")
EVAL = Path(os.environ.get("FRCNN_EVAL", HERE / "frcnn_deliverables/condition_evaluation"))
NAME = OUT.name
PREDICTIONS = OUT / "predictions.json"
SPEED = EVAL / "speed.json"
RAW = EVAL / "raw_predictions.json.gz"   # every box at conf 0.001
LOWCONF = OUT / "predictions_lowconf.json"
# class order of the fine-tuned model (frcnn_deliverables/scripts/common.py), in team names
CLASSES = ["person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]



def main() -> None:
    raw = json.loads(PREDICTIONS.read_text())
    speed = json.loads(SPEED.read_text())
    ms = float(speed["batch1_ms_per_image"])
    # linking uses predictions.json (score >= 0.25), headline classes only; orig_index maps back
    # to each box's position in predictions.json so matched_prediction.index points into that file
    predicted, orig_index = {}, {}
    for image in raw["images"]:
        idx = [i for i, p in enumerate(image["predictions"]) if p["category"] in infer.HEADLINE]
        orig_index[image["image_id"]] = idx
        predicted[image["image_id"]] = {"image_id": image["image_id"], "inference_ms": ms,
                                        "predictions": [image["predictions"][i] for i in idx]}

    # scoring uses every box down to conf 0.001, as the other tracks' predictions.json files do
    with gzip.open(RAW, "rt") as f:
        low = {}
        for p in json.load(f)["images"]:
            dets = [{"category": CLASSES[c], "bbox": b, "score": sc}
                    for b, sc, c in zip(p["boxes"], p["scores"], p["classes"]) if CLASSES[c] in infer.HEADLINE]
            low[p["name"]] = {"image_id": p["name"], "inference_ms": ms, "predictions": dets}

    shared_rows = fr.read_rows(REPO / "Dataset/subsets/shared_val.csv")
    snow_rows = fr.read_rows(rt.SNOW_MANIFEST)
    shared_ids = {r["image_id"] for r in shared_rows}
    snow_ids = {r["image_id"] for r in snow_rows}

    # ground truth for every val image; condition by the shared.yaml rule (None if undefined)
    all_rows = []
    for path in sorted(infer.LABELS.glob("*.json")):
        attributes, _ = infer.load_label(path)
        all_rows.append({"image_id": f"{path.stem}.jpg", "weather": attributes.get("weather", ""),
                         "timeofday": attributes.get("timeofday", ""),
                         "condition": infer.condition_of(attributes)})
    _, _, linked = fr.link_all(all_rows, predicted, lambda row: row["condition"])
    for image in linked:
        idx = orig_index[image["image_id"]]
        for gt in image["ground_truth"]:
            if gt["matched_prediction"]:
                gt["matched_prediction"]["index"] = idx[gt["matched_prediction"]["index"]]
        for fa in image["false_alarms"]:
            fa["index"] = idx[fa["index"]]
        image["in_shared_1600"] = image["image_id"] in shared_ids
        image["in_snow_400"] = image["image_id"] in snow_ids
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ground_truth.json").write_text(json.dumps({
        "join": f"results/{NAME}/predictions.json on image_id",
        "iou": rt.IOU_THRESHOLD,
        "confidence": rt.SCORE_THRESHOLD,
        "assignment": "greedy by score, class-agnostic",
        "classes": sorted(infer.HEADLINE),
        "condition_rule": "configs/shared.yaml condition_priority; null when weather or timeofday is undefined",
        "images": linked,
    }, separators=(",", ":")))

    # same scoring as the other tracks, on the shared 1,600 and snow 400 lists
    matrices, grouped, _ = fr.link_all(shared_rows, low, lambda row: row["condition"])
    snow_matrices, snow_grouped, _ = fr.link_all(snow_rows, low, lambda row: "snow")
    keep_ids = [r["image_id"] for r in shared_rows] + [r["image_id"] for r in snow_rows if r["image_id"] not in shared_ids]
    LOWCONF.write_text(json.dumps({
        "model": NAME, "weights": raw.get("weights"), "input_size": raw.get("input_size"),
        "device": speed["device"], "score_threshold": 0.001,
        "note": "shared 1,600 + snow 400 images, 8 headline classes, every box down to 0.001 like the other "
                "tracks' predictions.json; predictions.json has all 10,000 images at 0.25 and up",
        "images": [low[i] for i in keep_ids]}, separators=(",", ":")))
    confusion = OUT / "confusion"
    for name, condition in fr.COMPARISON:
        rt.write_matrix(confusion / f"{name}.csv", matrices[condition])
    rt.write_matrix(confusion / "snow.csv", snow_matrices["snow"])

    comparison = {
        "model": NAME,
        "confidence": rt.SCORE_THRESHOLD,
        "iou": rt.IOU_THRESHOLD,
        "snow_rule": "weather snowy and timeofday not night. Snowy nights stay in night.",
        "inference_ms_note": f"batch-1 forward on {speed['device']}, one figure for every image",
        "conditions": {},
    }
    for name, condition in fr.COMPARISON:
        score = rt.score_group(grouped[condition])
        score["mean_inference_ms"] = round(ms, 2)
        comparison["conditions"][name] = score
    snow_score = rt.score_group(snow_grouped["snow"])
    snow_score["mean_inference_ms"] = round(ms, 2)
    comparison["conditions"]["snow"] = snow_score
    (OUT / "condition_comparison.json").write_text(json.dumps(comparison, indent=2))

    records = [r for group in grouped.values() for r in group]
    overall = infer.mean_average_precision(records)
    tp = fp = fn = 0
    by_condition = {}
    for condition, group in grouped.items():
        s = rt.score_group(group)
        tp, fp, fn = tp + s["tp"], fp + s["fp"], fn + s["fn"]
        s["mean_inference_ms"] = round(ms, 2)
        by_condition[condition] = s
    summary = {
        "images": len(records),
        "model": NAME,
        "weights": raw.get("weights"),
        "device": speed["device"],
        "input_size": raw.get("input_size"),
        "confidence": rt.SCORE_THRESHOLD,
        "iou": rt.IOU_THRESHOLD,
        "mAP": overall["mAP"],
        "mAP50": overall["mAP50"],
        "AP50_per_class": overall["AP50_per_class"],
        **rt.rates(tp, fp, fn),
        "mean_inference_ms": round(ms, 2),
        "timing_note": comparison["inference_ms_note"],
        "by_condition": by_condition,
        "predictions": f"results/{NAME}/predictions.json",
        "predictions_lowconf": f"results/{NAME}/predictions_lowconf.json",
        "ground_truth": f"results/{NAME}/ground_truth.json",
        "note": "mAP from every box down to 0.001 (predictions_lowconf.json), precision/recall at 0.25, as for the other tracks",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"ground_truth.json: {len(linked)} images, "
          f"{sum(len(i['ground_truth']) for i in linked)} objects")
    print(f"shared 1600: mAP {summary['mAP']} mAP50 {summary['mAP50']} P {summary['precision']} R {summary['recall']}")
    for name, score in comparison["conditions"].items():
        print(f"{name:6s} mAP {score['mAP']}  mAP50 {score['mAP50']}  P {score['precision']}  R {score['recall']}")


if __name__ == "__main__":
    main()
