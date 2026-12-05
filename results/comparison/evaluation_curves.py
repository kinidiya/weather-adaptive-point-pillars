
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = PROJECT_ROOT / "results" / "rtdetr" / "predictions.json"

GROUND_TRUTH_FILE = PROJECT_ROOT / "results" / "rtdetr" / "ground_truth.json"

OUTPUT_DIR = PROJECT_ROOT / "results" / "comparison" / "curves"

IOU_THRESHOLD = 0.50
CONFIDENCE_THRESHOLDS = np.arange(0.00, 1.001, 0.01)


# --------------------------------------------------
# LOAD JSON FILES
# --------------------------------------------------

with open(PREDICTIONS_FILE, "r") as f:
    predictions_data = json.load(f)

with open(GROUND_TRUTH_FILE, "r") as f:
    ground_truth_data = json.load(f)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Map predictions to their corresponding image IDs
prediction_map = {
    image["image_id"]: image.get("predictions", [])
    for image in predictions_data["images"]
}

print("Loaded predictions:", len(prediction_map))
print("Loaded ground-truth images:", len(ground_truth_data["images"]))


# --------------------------------------------------
# IOU CALCULATION
# --------------------------------------------------

def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union between two boxes.

    Box format: [x1, y1, x2, y2]
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = intersection_width * intersection_height

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# --------------------------------------------------
# MATCH PREDICTIONS TO GROUND TRUTH
# --------------------------------------------------

def evaluate_image(predictions, ground_truth, confidence_threshold):
    """
    Greedy, score-sorted, class-agnostic matching.

    Each prediction can match at most one ground-truth object.
    Each ground-truth object can match at most one prediction.
    """

    # Keep predictions above the confidence threshold
    predictions = [
        p for p in predictions
        if p["score"] >= confidence_threshold
    ]

    # Sort by confidence, highest first
    predictions = sorted(
        predictions,
        key=lambda p: p["score"],
        reverse=True
    )

    matched_gt = set()

    tp = 0
    fp = 0

    for prediction in predictions:

        best_iou = 0.0
        best_gt_idx = None

        for gt_idx, gt in enumerate(ground_truth):

            if gt_idx in matched_gt:
                continue

            iou = calculate_iou(
                prediction["bbox"],
                gt["bbox"]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        # Match if IoU exceeds threshold
        if best_gt_idx is not None and best_iou >= IOU_THRESHOLD:

            tp += 1
            matched_gt.add(best_gt_idx)

        else:
            fp += 1

    fn = len(ground_truth) - len(matched_gt)

    return tp, fp, fn


# --------------------------------------------------
# EVALUATE ALL CONDITIONS
# --------------------------------------------------

condition_images = defaultdict(list)

for image in ground_truth_data["images"]:

    condition = image["condition"]

    condition_images[condition].append(image)


results = []

for condition, images in condition_images.items():

    print(f"\nEvaluating condition: {condition}")

    total_ground_truth = sum(
        len(image["ground_truth"])
        for image in images
    )

    print("Images:", len(images))
    print("Ground-truth objects:", total_ground_truth)

    for confidence in CONFIDENCE_THRESHOLDS:

        total_tp = 0
        total_fp = 0
        total_fn = 0

        for image in images:

            image_id = image["image_id"]

            predictions = prediction_map.get(image_id, [])
            ground_truth = image["ground_truth"]

            tp, fp, fn = evaluate_image(
                predictions,
                ground_truth,
                confidence
            )

            total_tp += tp
            total_fp += fp
            total_fn += fn

        # Calculate metrics
        precision = (
            total_tp / (total_tp + total_fp)
            if total_tp + total_fp > 0
            else 0.0
        )

        recall = (
            total_tp / (total_tp + total_fn)
            if total_tp + total_fn > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        results.append({
            "condition": condition,
            "confidence": confidence,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn
        })


# --------------------------------------------------
# SAVE RESULTS TO CSV
# --------------------------------------------------

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "evaluation_metrics.csv"

df.to_csv(csv_path, index=False)

print("\nSaved metrics:", csv_path)


# --------------------------------------------------
# PLOTTING FUNCTIONS
# --------------------------------------------------

def plot_metric(metric, title, ylabel, filename):

    plt.figure(figsize=(10, 6))

    for condition in df["condition"].unique():

        condition_df = df[
            df["condition"] == condition
        ]

        plt.plot(
            condition_df["confidence"],
            condition_df[metric],
            label=condition,
            linewidth=2
        )

    plt.xlabel("Confidence Threshold")
    plt.ylabel(ylabel)
    plt.title(title)

    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.grid(True, alpha=0.3)
    plt.legend(title="Condition")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.show()


# --------------------------------------------------
# 1. F1 VS CONFIDENCE
# --------------------------------------------------

plot_metric(
    metric="f1",
    title="F1 Score vs Confidence Threshold",
    ylabel="F1 Score",
    filename="f1_curve.png"
)


# --------------------------------------------------
# 2. PRECISION VS CONFIDENCE
# --------------------------------------------------

plot_metric(
    metric="precision",
    title="Precision vs Confidence Threshold",
    ylabel="Precision",
    filename="precision_curve.png"
)


# --------------------------------------------------
# 3. RECALL VS CONFIDENCE
# --------------------------------------------------

plot_metric(
    metric="recall",
    title="Recall vs Confidence Threshold",
    ylabel="Recall",
    filename="recall_curve.png"
)


# --------------------------------------------------
# 4. PRECISION-RECALL CURVE
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for condition in df["condition"].unique():

    condition_df = df[
        df["condition"] == condition
    ]

    plt.plot(
        condition_df["recall"],
        condition_df["precision"],
        label=condition,
        linewidth=2
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.grid(True, alpha=0.3)
plt.legend(title="Condition")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# BEST F1 THRESHOLD PER CONDITION
# --------------------------------------------------

print("\nBEST CONFIDENCE THRESHOLD PER CONDITION")

best_results = (
    df.loc[df.groupby("condition")["f1"].idxmax()]
    .sort_values("condition")
)

print(
    best_results[
        ["condition", "confidence", "precision", "recall", "f1"]
    ].to_string(index=False)
)

print("\nAll plots saved to:", OUTPUT_DIR)
