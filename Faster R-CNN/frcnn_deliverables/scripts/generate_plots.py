"""Training and condition plots, named like Victoria's.

training/plots/: loss_curves.png, map50.png, map50_95.png, precision_recall.png
condition_evaluation/graphs/: map_comparison.png, precision_recall.png,
    inference_latency.png, inference_fps.png
Condition graphs put Faster R-CNN next to YOLO11s when her condition_results.csv is in the repo.

    python generate_plots.py --run runs/frcnn --deliverables ..
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
YOLO_CSV = REPO / "YOLO/yolo_deliverables/condition_evaluation/condition_results.csv"
CONDS = ["clear", "rainy", "snowy", "night"]
FR, YO = "#1f6fb2", "#c8553d"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def training_plots(run, out):
    rows = read(run / "results.csv")
    if not rows:
        return
    out.mkdir(parents=True, exist_ok=True)
    ep = [int(r["epoch"]) for r in rows]
    col = lambda k: [float(r[k]) for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    for k in ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]:
        ax.plot(ep, col(f"train/{k}"), marker="o", label=k)
    ax.set(xlabel="epoch", ylabel="train loss", title="Faster R-CNN training losses")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "loss_curves.png", dpi=150); plt.close(fig)

    for key, name, fn in [("metrics/mAP50(B)", "val mAP50", "map50.png"),
                          ("metrics/mAP50-95(B)", "val mAP50-95", "map50_95.png")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ep, col(key), marker="o", color=FR)
        ax.set(xlabel="epoch", ylabel=name, title=f"Faster R-CNN {name}")
        fig.tight_layout(); fig.savefig(out / fn, dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ep, col("metrics/precision(B)"), marker="o", label="precision")
    ax.plot(ep, col("metrics/recall(B)"), marker="o", label="recall")
    ax.set(xlabel="epoch", title="Faster R-CNN val precision and recall")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "precision_recall.png", dpi=150); plt.close(fig)


def bars(ax, series, ylabel, title):
    x = np.arange(len(CONDS))
    w = 0.8 / len(series)
    for i, (label, vals, color) in enumerate(series):
        b = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=label, color=color)
        ax.bar_label(b, fmt="%.3g", fontsize=7)
    ax.set_xticks(x, CONDS)
    ax.set(ylabel=ylabel, title=title)
    ax.legend()


def condition_plots(cond_csv, out):
    fr = {r["condition"]: r for r in read(cond_csv)}
    yo = {r["condition"]: r for r in read(YOLO_CSV)} if YOLO_CSV.exists() else {}
    out.mkdir(parents=True, exist_ok=True)

    def series(key):
        s = [("Faster R-CNN", [float(fr[c][key]) if c in fr else 0 for c in CONDS], FR)]
        if yo:
            s.append(("YOLO11s", [float(yo[c][key]) if c in yo else 0 for c in CONDS], YO))
        return s

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bars(axes[0], series("mAP50"), "mAP50", "mAP50 by condition")
    bars(axes[1], series("mAP50-95"), "mAP50-95", "mAP50-95 by condition")
    fig.tight_layout(); fig.savefig(out / "map_comparison.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bars(axes[0], series("precision"), "precision", "Precision by condition")
    bars(axes[1], series("recall"), "recall", "Recall by condition")
    fig.tight_layout(); fig.savefig(out / "precision_recall.png", dpi=150); plt.close(fig)

    for key, fn, label in [("inference_ms_per_image", "inference_latency.png", "ms per image (batch 16)"),
                           ("inference_fps", "inference_fps.png", "images per second (batch 16)")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars(ax, series(key), label, label)
        fig.tight_layout(); fig.savefig(out / fn, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="training run folder with results.csv")
    ap.add_argument("--deliverables", default=str(Path(__file__).resolve().parents[1]))
    a = ap.parse_args()
    d = Path(a.deliverables)
    if a.run:
        training_plots(Path(a.run), d / "training/plots")
    cond_csv = d / "condition_evaluation/condition_results.csv"
    if cond_csv.exists():
        condition_plots(cond_csv, d / "condition_evaluation/graphs")


if __name__ == "__main__":
    main()
