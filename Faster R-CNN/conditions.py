"""Snow comparison and per-condition confusion matrices for Faster R-CNN.

Same procedure as RT-DETR/conditions.py, applied to the Faster R-CNN files, so
the two tracks are compared by identical code. Diya's script supplies the
matching, the confusion matrix and the scoring; this file only points it at
results/faster_rcnn/.

Inputs (run infer.py for both first):
    results/faster_rcnn/predictions.json        the 1,600-image shared list
    results/faster_rcnn/snow/predictions.json   Dataset/subsets/snow_val.csv

    python "Faster R-CNN/infer.py" --manifest Dataset/subsets/snow_val.csv --out-dir results/faster_rcnn/snow
    python "Faster R-CNN/conditions.py"

Outputs, in the same layout as results/rtdetr/:
    results/faster_rcnn/confusion/{night,clear,rain,other,snow}.csv
    results/faster_rcnn/ground_truth.json
    results/faster_rcnn/snow/ground_truth.json
    results/faster_rcnn/condition_comparison.json

All 400 snow images are predicted fresh by the snow run, so none are reused
from the shared list. Unlike the RT-DETR file, "other" is kept in the
comparison so the table covers every condition the model was run on.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# RT-DETR/conditions.py does "import infer"; put its folder first so that
# resolves to RT-DETR/infer.py and not to this folder's infer.py.
sys.path.insert(0, str(REPO / "RT-DETR"))
import conditions as rt  # noqa: E402

infer = rt.infer
OUT = REPO / "results/faster_rcnn"
PREDICTIONS = OUT / "predictions.json"
SNOW_DIR = OUT / "snow"
CONFUSION_DIR = OUT / "confusion"
COMPARISON = (
    ("night", "nighttime"),
    ("clear", "clear"),
    ("rain", "rainy"),
    ("other", "other"),
)


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def link_all(rows: list[dict], predicted: dict[str, dict], condition_of_row) -> tuple:
    matrices: dict[str, dict] = {}
    grouped: dict[str, list[dict]] = {}
    linked = []
    for row in rows:
        image_id = row["image_id"]
        if image_id not in predicted:
            raise SystemExit(f"No prediction for {image_id}")
        attributes, ground_truth = infer.load_label(infer.LABELS / f"{Path(image_id).stem}.json")
        image = predicted[image_id]
        matrix, linked_gt, false_alarms = rt.link_image(image["predictions"], ground_truth)
        condition = condition_of_row(row)
        rt.add_matrix(matrices.setdefault(condition, rt.empty_matrix()), matrix)
        grouped.setdefault(condition, []).append(
            {"condition": condition, "predictions": image["predictions"], "ground_truth": ground_truth}
        )
        linked.append(
            {
                "image_id": image_id,
                "condition": condition,
                "weather": row.get("weather") or attributes.get("weather", ""),
                "timeofday": row.get("timeofday") or attributes.get("timeofday", ""),
                "ground_truth": linked_gt,
                "false_alarms": false_alarms,
            }
        )
    return matrices, grouped, linked


def write_ground_truth(path: Path, join: str, linked: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "join": join,
                "iou": rt.IOU_THRESHOLD,
                "confidence": rt.SCORE_THRESHOLD,
                "assignment": "greedy by score, class-agnostic",
                "images": linked,
            },
            indent=2,
        )
    )


def mean_ms(predicted: dict[str, dict], image_ids: list[str]) -> float:
    values = [predicted[image_id]["inference_ms"] for image_id in image_ids]
    return round(sum(values) / len(values), 2)


def main() -> None:
    snow_file = SNOW_DIR / "predictions.json"
    if not snow_file.is_file():
        raise SystemExit(f"Missing {snow_file}; run the snow inference first (see the docstring)")

    shared_rows = read_rows(REPO / "Dataset/subsets/shared_val.csv")
    snow_rows = read_rows(rt.SNOW_MANIFEST)
    predicted = rt.load_predictions(PREDICTIONS)
    snow_predicted = rt.load_predictions(snow_file)

    matrices, grouped, linked = link_all(shared_rows, predicted, lambda row: row["condition"])
    write_ground_truth(OUT / "ground_truth.json", "results/faster_rcnn/predictions.json on image_id", linked)

    snow_matrices, snow_grouped, snow_linked = link_all(snow_rows, snow_predicted, lambda row: "snow")
    write_ground_truth(
        SNOW_DIR / "ground_truth.json", "results/faster_rcnn/snow/predictions.json on image_id", snow_linked
    )

    for name, condition in COMPARISON:
        rt.write_matrix(CONFUSION_DIR / f"{name}.csv", matrices[condition])
    rt.write_matrix(CONFUSION_DIR / "snow.csv", snow_matrices["snow"])

    snowy_inside: dict[str, int] = {}
    for row in shared_rows:
        if row["weather"] == "snowy":
            snowy_inside[row["condition"]] = snowy_inside.get(row["condition"], 0) + 1

    comparison = {
        "model": "faster_rcnn",
        "confidence": rt.SCORE_THRESHOLD,
        "iou": rt.IOU_THRESHOLD,
        "snow_rule": "weather snowy and timeofday not night. Snowy nights stay in night.",
        "snow_reused_from_shared_predictions": 0,
        "snowy_images_inside_shared_1600": snowy_inside,
        "conditions": {},
    }
    for name, condition in COMPARISON:
        score = rt.score_group(grouped[condition])
        ids = [row["image_id"] for row in shared_rows if row["condition"] == condition]
        score["mean_inference_ms"] = mean_ms(predicted, ids)
        comparison["conditions"][name] = score
    snow_score = rt.score_group(snow_grouped["snow"])
    snow_score["mean_inference_ms"] = mean_ms(snow_predicted, [row["image_id"] for row in snow_rows])
    comparison["conditions"]["snow"] = snow_score

    (OUT / "condition_comparison.json").write_text(json.dumps(comparison, indent=2))
    for name, score in comparison["conditions"].items():
        print(
            f"{name:6s} mAP {score['mAP']}  mAP50 {score['mAP50']}  "
            f"P {score['precision']}  R {score['recall']}  {score['mean_inference_ms']} ms"
        )


if __name__ == "__main__":
    main()
