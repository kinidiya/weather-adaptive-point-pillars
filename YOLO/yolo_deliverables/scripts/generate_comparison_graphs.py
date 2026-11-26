import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

csv_path = Path("condition_eval/condition_results.csv")
output_dir = Path("condition_eval/graphs")
output_dir.mkdir(parents=True, exist_ok=True)

with open(csv_path, newline="") as f:
    rows = list(csv.DictReader(f))

conditions = [r["condition"].capitalize() for r in rows]

def values(key):
    return [float(r[key]) for r in rows]

# 1. mAP comparison
x = np.arange(len(conditions))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - width/2, values("mAP50"), width, label="mAP50")
ax.bar(x + width/2, values("mAP50-95"), width, label="mAP50-95")
ax.set_ylabel("Mean Average Precision")
ax.set_title("YOLO11s Detection Performance Across Conditions")
ax.set_xticks(x, conditions)
ax.set_ylim(0, 0.7)
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(output_dir / "map_comparison.png", dpi=200)
plt.close(fig)

# 2. Precision and recall
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - width/2, values("precision"), width, label="Precision")
ax.bar(x + width/2, values("recall"), width, label="Recall")
ax.set_ylabel("Score")
ax.set_title("YOLO11s Precision and Recall Across Conditions")
ax.set_xticks(x, conditions)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(output_dir / "precision_recall.png", dpi=200)
plt.close(fig)

# 3. Inference speed
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(conditions, values("inference_fps"))
ax.set_ylabel("Images per second")
ax.set_title("YOLO11s Inference Throughput Across Conditions")
ax.grid(axis="y", alpha=0.3)

for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height(),
            f"{bar.get_height():.1f}",
            ha="center", va="bottom")

fig.tight_layout()
fig.savefig(output_dir / "inference_fps.png", dpi=200)
plt.close(fig)

# 4. Inference latency
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(conditions, values("inference_ms_per_image"))
ax.set_ylabel("Milliseconds per image")
ax.set_title("YOLO11s Inference Latency Across Conditions")
ax.grid(axis="y", alpha=0.3)

for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height(),
            f"{bar.get_height():.3f}",
            ha="center", va="bottom")

fig.tight_layout()
fig.savefig(output_dir / "inference_latency.png", dpi=200)
plt.close(fig)

print(f"Generated graphs in {output_dir}/")
for path in sorted(output_dir.glob("*.png")):
    print(path)
