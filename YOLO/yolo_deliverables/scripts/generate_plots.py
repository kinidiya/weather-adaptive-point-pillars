
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Load training history
csv_path = "results_complete.csv"
output_dir = "plots"
os.makedirs(output_dir, exist_ok=True)

with open(csv_path, newline="") as f:
    reader = csv.DictReader(f)
    data = list(reader)

epochs = [int(row["epoch"]) for row in data]

# Extract metrics
def get_metric(name):
    return [float(row[name]) for row in data]

# Consistent plot formatting
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300,
                bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


# 1. Training and validation losses
plt.figure(figsize=(10, 6))

losses = [
    ("train/box_loss", "Training Box Loss"),
    ("val/box_loss", "Validation Box Loss"),
    ("train/cls_loss", "Training Classification Loss"),
    ("val/cls_loss", "Validation Classification Loss"),
    ("train/dfl_loss", "Training DFL Loss"),
    ("val/dfl_loss", "Validation DFL Loss"),
]

for column, label in losses:
    plt.plot(epochs, get_metric(column), label=label)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)
save_plot("loss_curves.png")


# 2. Precision and Recall
plt.figure(figsize=(10, 6))

plt.plot(epochs, get_metric("metrics/precision(B)"),
         label="Precision")
plt.plot(epochs, get_metric("metrics/recall(B)"),
         label="Recall")

plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title("Precision and Recall Across Training")
plt.legend()
plt.grid(True, alpha=0.3)
save_plot("precision_recall.png")


# 3. mAP50
plt.figure(figsize=(10, 6))

plt.plot(epochs, get_metric("metrics/mAP50(B)"),
         label="mAP50")

plt.xlabel("Epoch")
plt.ylabel("mAP50")
plt.title("mAP50 Across Training")
plt.legend()
plt.grid(True, alpha=0.3)
save_plot("map50.png")


# 4. mAP50-95
plt.figure(figsize=(10, 6))

plt.plot(epochs, get_metric("metrics/mAP50-95(B)"),
         label="mAP50-95")

plt.xlabel("Epoch")
plt.ylabel("mAP50-95")
plt.title("mAP50-95 Across Training")
plt.legend()
plt.grid(True, alpha=0.3)
save_plot("map50_95.png")


print("\nAll four plots generated successfully!")

