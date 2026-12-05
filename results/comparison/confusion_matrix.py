
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

csv_path = "../rtdetr/confusion/snow.csv"

print("Current working directory:", os.getcwd())
print("File exists:", os.path.exists(csv_path))

df = pd.read_csv(csv_path)

df = pd.read_csv(csv_path, index_col=0)

print("Index:", df.index.tolist())
print("Columns:", df.columns.tolist())

cm = df.drop(index="false alarm", columns="missed")

plt.figure(figsize=(12, 9))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=cm.columns,
    yticklabels=cm.index
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Ground Truth Class")
plt.tight_layout()
plt.savefig("confusion_matrix_rtdetr_snow.png", dpi=300)
plt.show()


cm_normalized = cm.div(cm.sum(axis=1), axis=0)

plt.figure(figsize=(12, 9))
sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=cm.columns,
    yticklabels=cm.index,
    vmin=0,
    vmax=1
)

plt.title("Normalized Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Ground Truth Class")
plt.tight_layout()
plt.savefig("normalized_confusion_matrix_rtdetr_snow.png", dpi=300)
plt.show()
