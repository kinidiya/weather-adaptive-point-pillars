#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "comparison" / "graphs"
MODELS = ["Faster R-CNN", "RT-DETR", "YOLO"]
COLORS = {"Faster R-CNN": "#4C78A8", "RT-DETR": "#F58518", "YOLO": "#54A24B"}
CONDITIONS = ["clear", "rainy", "night", "snowy", "other"]


def read_condition_metrics() -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {m: {} for m in MODELS}

    faster_path = ROOT / "results/faster_rcnn_finetuned_42ep/condition_comparison.json"
    faster = json.loads(faster_path.read_text())
    for raw_condition, row in faster["conditions"].items():
        condition = {"night": "night", "clear": "clear", "rain": "rainy", "snow": "snowy"}.get(
            raw_condition.lower(), raw_condition.lower()
        )
        out["Faster R-CNN"][condition] = {
            "precision": float(row["precision"]),
            "recall": float(row["recall"]),
            "mAP50": float(row["mAP50"]),
            "inference_ms": float(row["mean_inference_ms"]),
        }

    rtdetr_path = ROOT / "results/rtdetr_bdd/condition_evaluation/condition_results.csv"
    with rtdetr_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            condition = row["condition"].strip().lower()
            if condition == "full":
                continue
            condition = {"snow": "snowy", "rain": "rainy"}.get(condition, condition)
            out["RT-DETR"][condition] = {
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "mAP50": float(row["mAP50"]),
                "inference_ms": float(row["inference_ms_per_image"]),
            }

    yolo_path = ROOT / "results/yolo/yolo_deliverables/condition_evaluation/condition_results.csv"
    with yolo_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            condition = row["condition"].strip().lower()
            condition = {"snow": "snowy", "rain": "rainy"}.get(condition, condition)
            out["YOLO"][condition] = {
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "mAP50": float(row["mAP50"]),
                "inference_ms": float(row["inference_ms_per_image"]),
            }

    for model_rows in out.values():
        for row in model_rows.values():
            p, r = row["precision"], row["recall"]
            row["F1"] = (2 * p * r / (p + r)) if p + r else 0.0
    return out


def read_overall_metrics() -> dict[str, dict[str, float]]:
    faster = json.loads((ROOT / "results/faster_rcnn_finetuned_42ep/summary.json").read_text())
    rtdetr_rows = list(
        csv.DictReader((ROOT / "results/rtdetr_bdd/condition_evaluation/condition_results.csv").open())
    )
    rtdetr = next(row for row in rtdetr_rows if row["condition"].strip().lower() == "full")
    yolo_rows = list(
        csv.DictReader((ROOT / "results/yolo/yolo_deliverables/training/results.csv").open())
    )
    yolo = yolo_rows[-1]
    return {
        "Faster R-CNN": {
            "Precision": float(faster["precision"]),
            "Recall": float(faster["recall"]),
            "mAP50": float(faster["mAP50"]),
            "mAP50–95": float(faster["mAP"]),
        },
        "RT-DETR": {
            "Precision": float(rtdetr["precision"]),
            "Recall": float(rtdetr["recall"]),
            "mAP50": float(rtdetr["mAP50"]),
            "mAP50–95": float(rtdetr["mAP50-95"]),
        },
        "YOLO": {
            "Precision": float(yolo["metrics/precision(B)"]),
            "Recall": float(yolo["metrics/recall(B)"]),
            "mAP50": float(yolo["metrics/mAP50(B)"]),
            "mAP50–95": float(yolo["metrics/mAP50-95(B)"]),
        },
    }


def save_condition_chart(data: dict[str, dict[str, dict[str, float]]]) -> None:
    metrics = ["precision", "recall", "mAP50", "F1"]
    titles = ["Precision", "Recall", "mAP50", "F1 at saved operating point"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    x = np.arange(len(CONDITIONS))
    width = 0.24
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for i, model in enumerate(MODELS):
            vals = [data[model].get(c, {}).get(metric, np.nan) for c in CONDITIONS]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=model, color=COLORS[model])
            for bar, value in zip(bars, vals):
                if np.isfinite(value):
                    ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                                xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
        ax.set_title(title)
        ax.set_xticks(x, [c.title() for c in CONDITIONS])
        ax.set_ylim(0, 0.9)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylabel("Score")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("BDD100K condition results as saved", y=1.04, fontsize=15)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / "condition_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_overall_chart(data: dict[str, dict[str, float]]) -> None:
    metrics = ["Precision", "Recall", "mAP50", "mAP50–95"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(metrics))
    width = 0.24
    for i, model in enumerate(MODELS):
        vals = [data[model][m] for m in metrics]
        ax.bar(x + (i - 1) * width, vals, width, label=model, color=COLORS[model])
        for j, value in enumerate(vals):
            ax.annotate(f"{value:.3f}", (x[j] + (i - 1) * width, value),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Score")
    ax.set_title("Overall metrics from each folder's saved summary")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(OUT / "overall_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_latency_chart(data: dict[str, dict[str, dict[str, float]]]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(CONDITIONS))
    width = 0.24
    for i, model in enumerate(MODELS):
        vals = [data[model].get(c, {}).get("inference_ms", np.nan) for c in CONDITIONS]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=model, color=COLORS[model])
        for bar, value in zip(bars, vals):
            if np.isfinite(value):
                ax.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x, [c.title() for c in CONDITIONS])
    ax.set_ylabel("Reported inference time (ms/image)")
    ax.set_title("Saved per-condition inference timings")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout(rect=(0, 0.06, 1, 0.87))
    fig.savefig(OUT / "inference_time.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_faster_rcnn_confusions() -> None:
    """Plot normalized condition confusion matrices from Faster R-CNN CSVs."""
    conditions = ["clear", "rain", "night", "snow"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    image = None
    for index, (ax, condition) in enumerate(zip(axes.flat, conditions)):
        path = ROOT / "results" / "faster_rcnn_finetuned_42ep" / "confusion" / f"{condition}.csv"
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle))
        columns = rows[0][1:]
        row_labels = [row[0] for row in rows[1:]]
        counts = np.asarray([[float(value) for value in row[1:]] for row in rows[1:]])
        row_totals = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(counts, row_totals, out=np.zeros_like(counts), where=row_totals != 0)
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title({"clear": "Clear", "rain": "Rainy", "night": "Night", "snow": "Snowy"}[condition])
        ax.set_xticks(np.arange(len(columns)), columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=7)
        if index >= 2:
            ax.set_xlabel("Predicted class / missed")
        if index % 2 == 0:
            ax.set_ylabel("Ground-truth class / false alarm")
        for i in range(normalized.shape[0]):
            for j in range(normalized.shape[1]):
                value = normalized[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                            color="white" if value > 0.55 else "black", fontsize=7)
    fig.suptitle("Faster R-CNN normalized confusion matrices by condition", fontsize=14)
    fig.text(0.5, 0.02,
             "Cell values are fractions from 0.00 to 1.00. Rows are normalized independently; "
             "the false-alarm row is normalized over predicted classes.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0.02, 0.07, 0.98, 0.94), w_pad=2.5, h_pad=2.5)
    fig.savefig(OUT / "faster_rcnn_confusion_by_condition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def save_faster_rcnn_curves() -> None:
    """Calculate and plot confidence curves from the saved low-conf predictions."""
    result_dir = ROOT / "results" / "faster_rcnn_finetuned_42ep"
    pred_data = json.loads((result_dir / "predictions_lowconf.json").read_text())
    gt_data = json.loads((result_dir / "ground_truth.json").read_text())
    gt_by_id = {row["image_id"]: row for row in gt_data["images"]}
    selected_conditions = {
        "Clear": lambda row: row.get("condition") == "clear",
        "Rainy": lambda row: row.get("condition") == "rainy",
        "Night": lambda row: row.get("condition") == "nighttime",
        "Snowy": lambda row: row.get("in_snow_400", False),
    }
    classes = sorted(set(gt_data["classes"]))
    groups = {
        name: {"flags": [], "gt_count": 0}
        for name in selected_conditions
    }

    for pred_image in pred_data["images"]:
        gt_image = gt_by_id.get(pred_image["image_id"])
        if gt_image is None:
            continue
        active_groups = [name for name, selector in selected_conditions.items() if selector(gt_image)]
        if not active_groups:
            continue

        gt_by_class: dict[str, list[list[float]]] = {category: [] for category in classes}
        for item in gt_image["ground_truth"]:
            if item["category"] in gt_by_class:
                gt_by_class[item["category"]].append(item["bbox"])
        pred_by_class: dict[str, list[dict]] = {category: [] for category in classes}
        for item in pred_image["predictions"]:
            if item["category"] in pred_by_class:
                pred_by_class[item["category"]].append(item)

        image_flags: list[tuple[float, bool]] = []
        image_gt_count = sum(len(boxes) for boxes in gt_by_class.values())
        for category in classes:
            gts = gt_by_class[category]
            used: set[int] = set()
            for prediction in sorted(pred_by_class[category], key=lambda p: p["score"], reverse=True):
                best_index = None
                best_overlap = 0.5
                for gt_index, gt_box in enumerate(gts):
                    if gt_index in used:
                        continue
                    overlap = box_iou(prediction["bbox"], gt_box)
                    if overlap >= best_overlap:
                        best_overlap = overlap
                        best_index = gt_index
                if best_index is not None:
                    used.add(best_index)
                image_flags.append((float(prediction["score"]), best_index is not None))

        for name in active_groups:
            groups[name]["flags"].extend(image_flags)
            groups[name]["gt_count"] += image_gt_count

    thresholds = np.linspace(0.001, 0.999, 180)
    colors = {"Clear": "#4C78A8", "Rainy": "#F58518", "Night": "#54A24B", "Snowy": "#B279A2"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plots = [
        (axes[0, 0], "f1", "F1", "Confidence"),
        (axes[0, 1], "precision", "Precision", "Confidence"),
        (axes[1, 0], "recall", "Recall", "Confidence"),
        (axes[1, 1], "pr", "Precision", "Recall"),
    ]
    for condition, group in groups.items():
        scores = np.asarray([score for score, _ in group["flags"]])
        matches = np.asarray([matched for _, matched in group["flags"]], dtype=bool)
        gt_count = group["gt_count"]
        precisions, recalls, f1s = [], [], []
        for threshold in thresholds:
            kept = scores >= threshold
            tp = int(np.count_nonzero(matches & kept))
            fp = int(np.count_nonzero((~matches) & kept))
            fn = gt_count - tp
            precision = tp / (tp + fp) if tp + fp else 1.0
            recall = tp / gt_count if gt_count else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
        values = {"precision": precisions, "recall": recalls, "f1": f1s, "pr": precisions}
        xvalues = {"precision": thresholds, "recall": thresholds, "f1": thresholds, "pr": recalls}
        for ax, key, ylabel, xlabel in plots:
            ax.plot(xvalues[key], values[key], color=colors[condition], label=condition, linewidth=1.8)
            ax.set_title({"f1": "F1 vs confidence", "precision": "Precision vs confidence",
                          "recall": "Recall vs confidence", "pr": "Precision-recall"}[key])
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Faster R-CNN confidence curves by condition", y=1.04, fontsize=14)
    fig.text(0.5, 0.01,
             "Micro-averaged over the eight headline classes; class-aware greedy matching at IoU 0.50. "
             "Predictions are available down to confidence 0.001; snow subset may overlap the base groups.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(OUT / "faster_rcnn_curves_by_condition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    condition_data = read_condition_metrics()
    overall_data = read_overall_metrics()
    save_condition_chart(condition_data)
    save_overall_chart(overall_data)
    save_latency_chart(condition_data)
    save_faster_rcnn_confusions()
    save_faster_rcnn_curves()
    print(f"Wrote comparison charts to {OUT}")
    for path in sorted(OUT.glob("*.png")):
        print(f"  {path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
