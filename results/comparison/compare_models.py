
import json
import pandas as pd
import matplotlib.pyplot as plt


RTDETR_FILE = "summary_rtdetr.json"
FASTER_RCNN_FILE = "summary_fasterRCNN.json"
YOLO_FILE = "condition_results_YOLO.csv"
YOLO_COUNTS_FILE = "condition_summary_YOLo.csv"  # actual filename case (fails on Linux otherwise)


CONDITION_ALIASES = {
    "clear": "clear",
    "rain": "rainy",
    "rainy": "rainy",
    "night": "night",
    "nighttime": "night",
    "snow": "snowy",
    "snowy": "snowy",
    "other": "other",
}


def normalize_condition(condition):
    condition = str(condition).lower().strip()
    return CONDITION_ALIASES.get(condition, condition)


def load_json_model(filepath, model_name):
    with open(filepath, "r") as f:
        data = json.load(f)

    records = []

    for condition, values in data["by_condition"].items():

        records.append({
            "model": model_name,
            "condition": normalize_condition(condition),

            "images": values.get("images", None),

            "ground_truth_objects": (
                values["tp"] + values["fn"]
            ),

            "true_positives": values["tp"],
            "false_positives": values["fp"],
            "false_negatives": values["fn"],

            "classification_errors": 0,

            "precision_reported": values.get("precision", None),
            "recall_reported": values.get("recall", None),

            "mAP50": values.get("mAP50", None),
            "mAP50-95": None,

            "inference_ms_per_image": values.get(
                "mean_inference_ms", None
            ),

            "inference_fps": None,
        })

    return records


def load_yolo_data(metrics_filepath, counts_filepath):

    metrics = pd.read_csv(metrics_filepath)
    counts = pd.read_csv(counts_filepath)

    metrics["condition"] = metrics["condition"].apply(
        normalize_condition
    )

    counts["condition"] = counts["condition"].apply(
        normalize_condition
    )

    merged = pd.merge(
        metrics,
        counts,
        on="condition",
        suffixes=("_metrics", "_counts"),
        validate="one_to_one"
    )

    records = []

    for _, row in merged.iterrows():

        records.append({
            "model": "YOLO",
            "condition": row["condition"],

            "images": row["images"],

            "ground_truth_objects": row["ground_truth_objects"],

            "true_positives": row["true_positives"],
            "false_positives": row["false_positives"],
            "false_negatives": row["missed_detections"],

            "classification_errors": row["classification_errors"],

            "precision_reported": row["precision"],
            "recall_reported": row["recall"],

            "mAP50": row["mAP50"],
            "mAP50-95": row["mAP50-95"],

            "inference_ms_per_image": row[
                "inference_ms_per_image"
            ],

            "inference_fps": row["inference_fps"],
        })

    return records

def calculate_metrics(df):

    df["adjusted_fp"] = (
        df["false_positives"] + df["classification_errors"]
    )

    df["adjusted_fn"] = (
        df["false_negatives"] + df["classification_errors"]
    )

    df["count_precision"] = (
        df["true_positives"] /
        (df["true_positives"] + df["adjusted_fp"])
    )

    df["count_recall"] = (
        df["true_positives"] /
        (df["true_positives"] + df["adjusted_fn"])
    )

    df["f1"] = (
        2 * df["count_precision"] * df["count_recall"] /
        (df["count_precision"] + df["count_recall"])
    )

    for metric in [
        "true_positives",
        "adjusted_fp",
        "adjusted_fn",
    ]:

        df[f"{metric}_per_1000_gt"] = (
            df[metric] / df["ground_truth_objects"] * 1000
        )

    return df

def create_comparison_chart(df, metric, title, ylabel, filename):

    pivot = df.pivot_table(
        index="condition",
        columns="model",
        values=metric,
        aggfunc="mean"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.8
    )

    ax.set_title(title)
    ax.set_xlabel("Weather Condition")
    ax.set_ylabel(ylabel)

    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(filename, dpi=300)
    plt.close()

    print(f"Saved {filename}")

def main():

    records = []

    records += load_json_model(
        RTDETR_FILE,
        "RT-DETR"
    )

    records += load_json_model(
        FASTER_RCNN_FILE,
        "Faster R-CNN"
    )

    records += load_yolo_data(
        YOLO_FILE,
        YOLO_COUNTS_FILE
    )

    df = pd.DataFrame(records)

    df = calculate_metrics(df)

    df = df.sort_values(
        ["condition", "model"]
    )

    df.to_csv(
        "all_model_comparison.csv",
        index=False
    )

    print("\n========== DETECTION COUNTS ==========\n")

    print(df[[
        "model",
        "condition",
        "images",
        "ground_truth_objects",
        "true_positives",
        "adjusted_fp",
        "adjusted_fn",
    ]].to_string(index=False))

    print("\n========== PERFORMANCE METRICS ==========\n")

    print(df[[
        "model",
        "condition",
        "count_precision",
        "count_recall",
        "f1",
        "mAP50",
        "mAP50-95",
        "inference_ms_per_image",
        "inference_fps",
    ]].to_string(index=False))

    charts = [
        (
            "count_precision",
            "Precision by Weather Condition",
            "Precision",
            "precision_by_condition.png"
        ),
        (
            "count_recall",
            "Recall by Weather Condition",
            "Recall",
            "recall_by_condition.png"
        ),
        (
            "f1",
            "F1 Score by Weather Condition",
            "F1 Score",
            "f1_by_condition.png"
        ),
        (
            "mAP50",
            "mAP50 by Weather Condition",
            "mAP50",
            "map50_by_condition.png"
        ),
        (
            "mAP50-95",
            "mAP50-95 by Weather Condition",
            "mAP50-95",
            "map5095_by_condition.png"
        ),
        (
            "inference_ms_per_image",
            "Inference Time by Weather Condition",
            "Milliseconds per Image",
            "inference_time_by_condition.png"
        ),
        (
            "inference_fps",
            "Inference FPS by Weather Condition",
            "Frames per Second",
            "inference_fps_by_condition.png"
        ),
        (
            "true_positives_per_1000_gt",
            "True Positives per 1,000 Ground-Truth Objects",
            "TP per 1,000 GT Objects",
            "tp_by_condition.png"
        ),
        (
            "adjusted_fp_per_1000_gt",
            "False Positives per 1,000 Ground-Truth Objects",
            "FP per 1,000 GT Objects",
            "fp_by_condition.png"
        ),
        (
            "adjusted_fn_per_1000_gt",
            "False Negatives per 1,000 Ground-Truth Objects",
            "FN per 1,000 GT Objects",
            "fn_by_condition.png"
        ),
    ]

    for metric, title, ylabel, filename in charts:

        if metric in df.columns and df[metric].notna().any():

            create_comparison_chart(
                df,
                metric,
                title,
                ylabel,
                filename
            )

    print("\nSaved all_model_comparison.csv")
    print("Comparison complete!")


if __name__ == "__main__":
    main()
