# BDD100K weather-condition model comparison

This report compares the requested result folders: `faster_rcnn_finetuned_42ep`, `rtdetr_bdd`, and `yolo`. It summarizes their saved evaluation artifacts and records where the evaluations are not directly comparable.

## Main findings

- **RT-DETR has the strongest saved overall validation mAP** among the comparable Ultralytics training-run records: mAP50 0.5579 and mAP50–95 0.2911 at epoch 50. YOLO's final saved row is 0.5283 / 0.2980 at epoch 48. The mAP50–95 difference is small and favors YOLO; mAP50 favors RT-DETR. These are each model's training-run validation records, not the same explicitly documented balanced subset used by Faster R-CNN.
- **Faster R-CNN's five-condition evaluation has high recall** (0.72–0.74) and mAP50 (0.44–0.58), with its best mAP50 in rain (0.5761) and lowest in snow (0.4396). Its saved 19.89 ms/image timing was measured on an NVIDIA A100 MIG.
- **RT-DETR's condition evaluation is strongest in rain** by mAP50 (0.5411) and weakest at night (0.5241); its mAP50 range is relatively narrow. It reports about 9.42–9.49 ms/image.
- **YOLO has the highest reported precision and the lowest recall** of the three at its saved operating point. On its per-condition sets precision is 0.70–0.76 and recall 0.45–0.48. Its reported inference time is about 1.33–1.40 ms/image.
- The inference figures were produced on different devices and likely use different timing scopes. They are useful as within-run records, not a fair speed ranking.

## Overall results

| Model / artifact | Images / scope | Precision | Recall | mAP50 | mAP50–95 | Inference |
|---|---:|---:|---:|---:|---:|---:|
| Faster R-CNN | summary says 1,600; condition file describes 5 × 400 | 0.5331 | 0.7277 | 0.4633 | 0.2547* | 19.89 ms, A100 MIG |
| RT-DETR | `full` condition evaluation | 0.6541 | 0.5217 | 0.5580 | 0.2911 | 9.42 ms/image |
| YOLO | final saved training validation row, epoch 48 | 0.7272 | 0.4790 | 0.5283 | 0.2980 | condition eval: ~1.33–1.40 ms/image |

\* Faster R-CNN's `summary.json` labels 0.2547 as `mAP` and 0.4633 as `mAP50`; the file's detailed condition results contain separate AP and AP50. The summary describes the checkpoint as fine-tuned at epoch 8 despite the folder name `42ep`. Treat these aggregate metadata as internally inconsistent pending a rerun/reconciliation.

## Condition metrics

Numbers below are the saved per-condition values. `mAP50` is the most consistently available metric. Precision and recall are reported at the model's saved evaluation operating point; the confidence thresholds and exact sample composition are not fully consistent across folders.

| Condition | Faster R-CNN P / R / mAP50 | RT-DETR P / R / mAP50 | YOLO P / R / mAP50 |
|---|---:|---:|---:|
| Clear | 0.548 / 0.720 / 0.510 | 0.614 / 0.504 / 0.539 | 0.706 / 0.475 / 0.519 |
| Rainy | 0.532 / 0.740 / 0.576 | 0.728 / 0.512 / 0.541 | 0.760 / 0.464 / 0.527 |
| Night | 0.491 / 0.733 / 0.524 | 0.588 / 0.492 / 0.524 | 0.699 / 0.474 / 0.515 |
| Snowy | 0.526 / 0.722 / 0.440 | 0.739 / 0.530 / 0.583 | 0.727 / 0.452 / 0.498 |

**Condition takeaways:** Faster R-CNN leads recall in every listed condition. RT-DETR leads mAP50 in clear, rainy, and snowy conditions, while tying Faster R-CNN at night after rounding. YOLO has the highest precision in every condition and lower recall. Snow shows the largest separation in mAP50: RT-DETR 0.5826 versus Faster R-CNN 0.4396 and YOLO 0.4980. On the supplied numbers, this is a promising RT-DETR result, but the split definitions need to be aligned before calling it a definitive model advantage.

## Curves, confusion matrices, and additional evidence

Generated comparison charts are in [`graphs/`](graphs/): [condition metrics](graphs/condition_metrics.png), [overall metrics](graphs/overall_metrics.png), and [reported inference time](graphs/inference_time.png). Recreate them from the saved result files with `python3 results/comparison/generate_three_model_graphs.py`.

- **YOLO condition curves:** [F1](../yolo/yolo_deliverables/condition_evaluation/clear/BoxF1_curve.png), [precision vs confidence](../yolo/yolo_deliverables/condition_evaluation/clear/BoxP_curve.png), [precision-recall](../yolo/yolo_deliverables/condition_evaluation/clear/BoxPR_curve.png), and [recall vs confidence](../yolo/yolo_deliverables/condition_evaluation/clear/BoxR_curve.png), with corresponding files in `night`, `rainy`, and `snowy`.
- **RT-DETR condition curves:** same four curve types under [the full validation set](../rtdetr_bdd/condition_evaluation/full/) and each condition directory.
- **Confusion matrices:** both RT-DETR and YOLO include raw and normalized matrices per condition. Faster R-CNN has numeric per-condition matrices in [`confusion/`](../faster_rcnn_finetuned_42ep/confusion/). The classes are imbalanced, so normalized matrices are useful for comparing error rates; raw counts should be interpreted with each subset's size.
- **Training dynamics:** YOLO and RT-DETR have epoch histories and overall training plots. YOLO's saved CSV ends at epoch 48; RT-DETR's ends at epoch 50. Faster R-CNN's folder does not include a comparable epoch history here, and its summary's epoch wording conflicts with the folder name.
- **Examples:** YOLO's success/failure directory and RT-DETR/Faster R-CNN example images can help inspect whether misses cluster around small, occluded, or low-contrast objects. Examples are illustrative, not a performance estimate.

The curve images are model-specific plots and were generated from their own evaluation subsets. They should not be visually overlaid as if they came from one shared test set. Also, the saved Faster R-CNN files provide confusion matrices and point metrics but no corresponding confidence-sweep curve images.

## Comparability limits to resolve for a rigorous ranking

1. The model folders do not describe one common test cohort. Faster R-CNN's `condition_comparison.json` specifies 400 images each for night, clear, rain, other, and snow. RT-DETR has a `full` set plus condition-specific evaluations. YOLO's condition summary contains 5,346 clear, 3,929 night, 738 rainy, and 769 snowy images; clear and night are not mutually exclusive categories, and their counts differ substantially from the other models' balanced subsets.
2. Faster R-CNN's `summary.json` claims 1,600 total images and lists night/rain/clear/other, but the companion condition comparison has five categories totaling 2,000 images, including snow. Its `ground_truth.json` covers 10,000 images. These artifacts appear to represent different scopes or stages.
3. Timing devices differ: Faster R-CNN explicitly reports A100 MIG, RT-DETR's condition CSV does not record hardware, and YOLO's evaluator selects device 0. Preprocessing, batch size, warm-up, and timing boundaries also need to match before comparing latency.
4. Metric labels and thresholds vary. YOLO/RT-DETR training CSVs are Ultralytics validation summaries; Faster R-CNN's summary includes a separate low-confidence prediction file for mAP and a 0.25 score threshold for P/R. The source metadata should be reconciled before treating the aggregates as one benchmark.

For a defensible head-to-head, evaluate all three checkpoints on the same image IDs, use the same class mapping, image sizing, IoU rule and confidence sweep, split conditions into mutually exclusive categories, and benchmark latency on the same hardware with the same timing scope. The saved results still support useful directional observations above, especially the recall/precision tradeoff and the unusually strong reported RT-DETR snowy mAP50.
