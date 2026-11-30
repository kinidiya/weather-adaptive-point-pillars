from pathlib import Path
import csv
from ultralytics import YOLO

root = Path.cwd()

weights = Path.home() / "rob535_final_project" / "best_yolo11s_bdd100k_final.pt"

groups = ["clear", "rainy", "snowy", "night"]

output_dir = root / "condition_eval"
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "condition_results.csv"

fields = [
    "condition",
    "precision",
    "recall",
    "mAP50",
    "mAP50-95",
    "inference_ms_per_image",
    "inference_fps",
]

print("Loading model:", weights)
model = YOLO(str(weights))

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for group in groups:
        print(f"\n{'='*50}")
        print(f"Evaluating: {group.upper()}")
        print(f"{'='*50}")

        data_yaml = root / "eval_subsets" / group / "dataset.yaml"

        metrics = model.val(
            data=str(data_yaml),
            imgsz=640,
            batch=16,
            device=0,
            workers=4,
            project=str(output_dir),
            name=group,
            exist_ok=True,
            plots=True,
            verbose=True,
        )

        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map5095 = float(metrics.box.map)

        inference_ms = float(metrics.speed["inference"])
        inference_fps = 1000.0 / inference_ms if inference_ms > 0 else 0.0

        row = {
            "condition": group,
            "precision": precision,
            "recall": recall,
            "mAP50": map50,
            "mAP50-95": map5095,
            "inference_ms_per_image": inference_ms,
            "inference_fps": inference_fps,
        }

        writer.writerow(row)
        f.flush()

        print("\nRESULTS")
        for key, value in row.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

        print(f"Saved results to: {csv_path}")

print("\nAll condition evaluations completed.")
print("Final results:", csv_path)
