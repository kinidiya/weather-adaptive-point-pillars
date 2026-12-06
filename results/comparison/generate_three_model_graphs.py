#!/usr/bin/env python3
"""Three-model comparison charts on one evaluation standard.

Every number comes from the trained models' Ultralytics-style evaluation on the full
BDD100K val split (10,000 images), with the same four condition groups for all three
(Victoria's create_eval_subsets.py rules):

    clear / rainy / snowy  weather attribute, any time of day
    night                  timeofday == night, any weather
    (groups overlap: 3,274 of the 5,346 clear images are night; 3,051 images are in no group)

Sources:
    YOLO11s       results/yolo/yolo_deliverables/condition_evaluation/condition_results.csv
                  overall: results/yolo/yolo_deliverables/training/results_complete.csv, last row (epoch 50)
    RT-DETR       results/rtdetr_bdd/condition_evaluation/condition_results.csv ("full" row is overall)
    Faster R-CNN  "Faster R-CNN/frcnn_deliverables/condition_evaluation/condition_results.csv"
                  overall: team_condition_results.csv in the same folder, row subset=all, classes=10

The pretrained November models (results/rtdetr, results/faster_rcnn) and the team-format files in
results/faster_rcnn_finetuned*/ are scored on the 1,600-image subset with a different method, so
they are not read here.

    python3 results/comparison/generate_three_model_graphs.py
"""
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
CONDITIONS = ["clear", "rainy", "snowy", "night"]

FRCNN_EVAL = ROOT / "Faster R-CNN" / "frcnn_deliverables" / "condition_evaluation"
RTDETR_EVAL = ROOT / "results" / "rtdetr_bdd" / "condition_evaluation"
YOLO_EVAL = ROOT / "results" / "yolo" / "yolo_deliverables" / "condition_evaluation"
YOLO_TRAINING = ROOT / "results" / "yolo" / "yolo_deliverables" / "training" / "results_complete.csv"

CONDITION_FILES = {
    "Faster R-CNN": FRCNN_EVAL / "condition_results.csv",
    "RT-DETR": RTDETR_EVAL / "condition_results.csv",
    "YOLO": YOLO_EVAL / "condition_results.csv",
}
TIMING_SCOPE = {
    "Faster R-CNN": "A100 MIG, batch 16, AMP, incl. resize + NMS",
    "RT-DETR": "scope and hardware not recorded",
    "YOLO": "Ultralytics forward only, FP16, batch 16, excl. NMS",
}
GROUP_NOTE = ("BDD100K val, 10,000 images; same groups and Ultralytics-style metric for all three models. "
              "Clear/rainy/snowy = weather at any time of day, night = any weather "
              "(5,346 / 738 / 769 / 3,929 images; groups overlap).")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(handle)]


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def read_condition_metrics() -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {m: {} for m in MODELS}
    for model, path in CONDITION_FILES.items():
        for row in read_csv(path):
            condition = row["condition"].strip().lower()
            if condition not in CONDITIONS:
                continue
            p, r = float(row["precision"]), float(row["recall"])
            out[model][condition] = {
                "precision": p,
                "recall": r,
                "F1": f1(p, r),
                "mAP50": float(row["mAP50"]),
                "mAP50-95": float(row["mAP50-95"]),
                "inference_ms": float(row["inference_ms_per_image"]),
            }
    return out


def read_overall_metrics() -> dict[str, dict[str, float]]:
    frcnn = next(r for r in read_csv(FRCNN_EVAL / "team_condition_results.csv")
                 if r["subset"] == "all" and r["classes"] == "10")
    rtdetr = next(r for r in read_csv(CONDITION_FILES["RT-DETR"]) if r["condition"].strip().lower() == "full")
    yolo = read_csv(YOLO_TRAINING)[-1]
    return {
        "Faster R-CNN": {"Precision": float(frcnn["precision"]), "Recall": float(frcnn["recall"]),
                         "mAP50": float(frcnn["mAP50"]), "mAP50-95": float(frcnn["mAP50-95"])},
        "RT-DETR": {"Precision": float(rtdetr["precision"]), "Recall": float(rtdetr["recall"]),
                    "mAP50": float(rtdetr["mAP50"]), "mAP50-95": float(rtdetr["mAP50-95"])},
        "YOLO": {"Precision": float(yolo["metrics/precision(B)"]), "Recall": float(yolo["metrics/recall(B)"]),
                 "mAP50": float(yolo["metrics/mAP50(B)"]), "mAP50-95": float(yolo["metrics/mAP50-95(B)"])},
    }


def save_condition_chart(data: dict[str, dict[str, dict[str, float]]]) -> None:
    """Same layout as the original report figure: Precision, Recall, mAP50, F1 in a 2x2 grid."""
    order = ["clear", "rainy", "night", "snowy"]
    metrics = ["precision", "recall", "mAP50", "F1"]
    titles = ["Precision", "Recall", "mAP50", "F1 at saved operating point"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    x = np.arange(len(order))
    width = 0.24
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for i, model in enumerate(MODELS):
            vals = [data[model][c][metric] for c in order]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=model, color=COLORS[model])
            for bar, value in zip(bars, vals):
                ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
        ax.set_title(title)
        ax.set_xticks(x, [c.title() for c in order])
        ax.set_ylim(0, 0.9)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylabel("Score")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("BDD100K condition results", y=1.035, fontsize=15)
    fig.savefig(OUT / "condition_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_overall_chart(data: dict[str, dict[str, float]]) -> None:
    metrics = ["Precision", "Recall", "mAP50", "mAP50-95"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(metrics))
    width = 0.26
    for i, model in enumerate(MODELS):
        vals = [data[model][m] for m in metrics]
        ax.bar(x + (i - 1) * width, vals, width, label=model, color=COLORS[model])
        for j, value in enumerate(vals):
            ax.annotate(f"{value:.3f}", (x[j] + (i - 1) * width, value),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, ["Precision", "Recall", "mAP@0.50", "mAP@0.50:0.95"])
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Score")
    ax.set_title("Overall metrics, BDD100K val (10,000 images)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "overall_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


SPEED = ROOT / "results" / "comparison" / "speed_benchmark" / "speed_results.json"
SPEED_BY_CONDITION = ROOT / "results" / "comparison" / "speed_benchmark" / "speed_by_condition.json"
SPEED_NAME = {"Faster R-CNN": "Faster R-CNN", "RT-DETR": "RT-DETR-L", "YOLO": "YOLO11s"}


def save_latency_chart(data: dict[str, dict[str, dict[str, float]]]) -> None:
    """Same-GPU, same-scope benchmark (speed_benchmark/bench_speed.py): decoded image in memory to
    boxes on the host, incl. preprocessing and NMS, FP16, 640, confidence 0.25, median of 256 images."""
    # Per-condition benchmark: 256 images from each condition group, same layout as condition_metrics.png
    bench = json.loads(SPEED_BY_CONDITION.read_text())["results"]
    order = ["clear", "rainy", "night", "snowy"]
    panels = [(1, "One image at a time (batch size 1): real-time latency"),
              (16, "16 images at a time (batch size 16): time per image")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    x = np.arange(len(order))
    width = 0.24
    for ax, (bs, title) in zip(axes, panels):
        for i, model in enumerate(MODELS):
            vals = [bench[f"{c}_conf0.25_batch{bs}"][SPEED_NAME[model]]["ms_per_image_median"] for c in order]
            bars = ax.bar(x + (i - 1) * width, vals, width, color=COLORS[model], label=model)
            for bar, value in zip(bars, vals):
                ax.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
        ax.set_title(title)
        ax.set_xticks(x, [c.title() for c in order])
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylabel("Inference time (ms/image)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.9))
    fig.suptitle("Per-condition inference time, same GPU", y=1.03, fontsize=15)
    fig.savefig(OUT / "inference_time.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_faster_rcnn_confusions() -> None:
    """Faster R-CNN confusion matrices drawn the way Ultralytics draws the YOLO and RT-DETR ones
    (ConfusionMatrix.plot, normalize=True): one 12x9 in figure per condition at 250 dpi, seaborn
    Blues heatmap with colorbar, columns normalized, cells under 0.005 blank, title
    "Confusion Matrix Normalized". Also tiles the four into faster_rcnn_confusion_by_condition.png
    (clear, rainy / night, snowy, the same order as the report's YOLO and RT-DETR grids)."""
    import seaborn as sn
    from matplotlib.image import imread

    order = ["clear", "rainy", "night", "snowy"]
    paths = []
    for condition in order:
        rows = list(csv.reader((FRCNN_EVAL / condition / "confusion_matrix.csv").open(newline="")))
        labels = rows[0][1:]
        counts = np.asarray([[float(v) for v in row[1:]] for row in rows[1:]])
        array = counts / (counts.sum(0).reshape(1, -1) + 1e-9)
        array[array < 0.005] = np.nan
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_axes([0.235, 0.24, 0.535, 0.70])          # same placement as the Ultralytics plots
        cax = fig.add_axes([0.805, 0.24, 0.025, 0.70])
        sn.heatmap(array, ax=ax, cbar_ax=cax, annot=True, annot_kws={"size": 11}, cmap="Blues", fmt=".2f",
                   square=False, vmin=0.0, xticklabels=labels, yticklabels=labels).set_facecolor((1, 1, 1))
        ax.tick_params(axis="both", which="both", length=4, width=1, labelsize=16, left=True, bottom=True)
        plt.setp(ax.get_xticklabels(), rotation=90)
        plt.setp(ax.get_yticklabels(), rotation=0)
        cax.tick_params(labelsize=14, length=4)
        ax.set_xlabel("True", fontsize=12, labelpad=25)
        ax.set_ylabel("Predicted", fontsize=12, labelpad=25)
        ax.set_title("Confusion Matrix Normalized", fontsize=12, pad=25)
        path = OUT / f"confusion_matrix_normalized_frcnn_{condition}.png"
        fig.savefig(path, dpi=250)
        plt.close(fig)
        paths.append(path)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for ax, path in zip(axes.flat, paths):
        ax.imshow(imread(path))
        ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.02, hspace=0.02)
    fig.savefig(OUT / "faster_rcnn_confusion_by_condition.png", dpi=180)
    plt.close(fig)


def _old_faster_rcnn_confusions() -> None:
    """Faster R-CNN Ultralytics-style confusion matrices, normalized like the YOLO and RT-DETR ones.

    Rows are predicted class, columns are true class, both with a background entry; each column is
    divided by its total (Ultralytics' normalize=True), so the diagonal is the fraction of each true
    class detected and the background row is the fraction missed.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    for index, (ax, condition) in enumerate(zip(axes.flat, CONDITIONS)):
        rows = list(csv.reader((FRCNN_EVAL / condition / "confusion_matrix.csv").open(newline="")))
        true_labels = rows[0][1:]
        pred_labels = [row[0] for row in rows[1:]]
        counts = np.asarray([[float(v) for v in row[1:]] for row in rows[1:]])
        col_totals = counts.sum(axis=0, keepdims=True)
        normalized = np.divide(counts, col_totals, out=np.zeros_like(counts), where=col_totals != 0)
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(condition.title())
        ax.set_xticks(np.arange(len(true_labels)), true_labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(np.arange(len(pred_labels)), pred_labels, fontsize=7)
        if index >= 2:
            ax.set_xlabel("True")
        if index % 2 == 0:
            ax.set_ylabel("Predicted")
        for i in range(normalized.shape[0]):
            for j in range(normalized.shape[1]):
                value = normalized[i, j]
                if value >= 0.005:
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                            color="white" if value > 0.55 else "black", fontsize=6.5)
    fig.suptitle("Faster R-CNN normalized confusion matrices by condition", fontsize=14)
    fig.tight_layout(rect=(0.02, 0, 0.98, 0.95), w_pad=2.5, h_pad=2.5)
    fig.savefig(OUT / "faster_rcnn_confusion_by_condition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary(conditions: dict, overall: dict) -> None:
    """Machine-readable copy of every number plotted, for the report tables."""
    (OUT / "standardized_results.json").write_text(json.dumps(
        {"note": GROUP_NOTE, "overall": overall, "conditions": conditions,
         "timing_scope": TIMING_SCOPE,
         "sources": {m: str(p.relative_to(ROOT)) for m, p in CONDITION_FILES.items()}}, indent=2))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    condition_data = read_condition_metrics()
    overall_data = read_overall_metrics()
    save_condition_chart(condition_data)
    save_overall_chart(overall_data)
    save_latency_chart(condition_data)
    save_faster_rcnn_confusions()
    write_summary(condition_data, overall_data)
    print(f"Wrote comparison charts to {OUT}")
    for model in MODELS:
        o = overall_data[model]
        print(f"  {model:13s} overall P {o['Precision']:.4f} R {o['Recall']:.4f} "
              f"mAP50 {o['mAP50']:.4f} mAP50-95 {o['mAP50-95']:.4f}")


if __name__ == "__main__":
    main()
