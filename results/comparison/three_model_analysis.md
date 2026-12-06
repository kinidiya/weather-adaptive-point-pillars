# BDD100K weather-condition model comparison

All numbers here are the three trained models on one evaluation standard: the full BDD100K val split (10,000 images), the same four condition groups, and the same Ultralytics-style metric code (mAP50, mAP50-95, class-averaged precision and recall at each model's max-F1 confidence). Charts are in [`graphs/`](graphs/) and are rebuilt with `python3 results/comparison/generate_three_model_graphs.py`; every plotted number is also in `graphs/standardized_results.json`.

| Model | Condition results | Overall |
|---|---|---|
| YOLO11s, 50 epochs | `results/yolo/yolo_deliverables/condition_evaluation/condition_results.csv` | `results/yolo/yolo_deliverables/training/results_complete.csv`, epoch 50 |
| RT-DETR, 50 epochs | `results/rtdetr_bdd/condition_evaluation/condition_results.csv` | same file, `full` row |
| Faster R-CNN, 11 epochs | `Faster R-CNN/frcnn_deliverables/condition_evaluation/condition_results.csv` | `team_condition_results.csv`, row `all,10` |

**Condition groups** (Victoria's `create_eval_subsets.py`, used by all three): clear, rainy and snowy are the weather attribute at any time of day; night is time of day at any weather. Clear 5,346, rainy 738, snowy 769, night 3,929 images. The groups overlap (3,274 of the 5,346 clear images are night, and about 280 rainy and 270 snowy images are night), and 3,051 val images (overcast, partly cloudy, undefined weather, not night) are in no group. So "clear vs night" is not a clean day/night contrast. The RT-DETR condition split was checked by re-scoring its saved boxes (`results/rtdetr_bdd/boxes/`) on these groups, which reproduces its CSV to within 0.001.

## Overall

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Faster R-CNN (11 ep) | 0.7075 | 0.4667 | 0.4983 | 0.2633 |
| RT-DETR (50 ep) | 0.6541 | **0.5217** | **0.5580** | 0.2911 |
| YOLO11s (50 ep) | **0.7286** | 0.4780 | 0.5293 | **0.2986** |

## By condition

| Condition (images) | Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| Clear (5,346) | Faster R-CNN | 0.6867 | 0.4522 | 0.4831 | 0.2551 |
| | RT-DETR | 0.6139 | **0.5039** | **0.5392** | 0.2757 |
| | YOLO | **0.7057** | 0.4753 | 0.5191 | **0.2913** |
| Rainy (738) | Faster R-CNN | 0.7247 | 0.4711 | 0.5039 | 0.2684 |
| | RT-DETR | 0.7280 | **0.5125** | **0.5411** | 0.2917 |
| | YOLO | **0.7597** | 0.4643 | 0.5270 | **0.3009** |
| Snowy (769) | Faster R-CNN | 0.6902 | 0.4288 | 0.4741 | 0.2435 |
| | RT-DETR | **0.7393** | **0.5302** | **0.5826** | **0.3078** |
| | YOLO | 0.7267 | 0.4521 | 0.4980 | 0.2805 |
| Night (3,929) | Faster R-CNN | 0.6818 | 0.4509 | 0.4757 | 0.2438 |
| | RT-DETR | 0.5875 | **0.4919** | **0.5241** | 0.2689 |
| | YOLO | **0.6992** | 0.4743 | 0.5152 | **0.2844** |

## Findings

- **RT-DETR leads mAP50 in all four conditions and has the highest recall in all four.** YOLO leads mAP50-95 in clear, rainy and night; RT-DETR leads it in snow. YOLO has the highest precision in clear, rainy and night; RT-DETR in snow.
- **RT-DETR is the only model that scores better in snow than in clear weather** (mAP50-95 0.308 vs 0.276). It also varies most across conditions (mAP50 range 0.059, mAP50-95 range 0.039, best in snow, worst at night). YOLO varies least (0.029 and 0.020).
- **Faster R-CNN is last on both mAP metrics in every condition.** Its best condition is rain (0.268 mAP50-95) and its worst are snow and night (0.244 each). It does not have a recall advantage: its recall (0.43 to 0.47) is the lowest or close to it in every condition.
- **Training length is a confound.** Faster R-CNN trained 11 epochs, the other two 50. At epoch 11 YOLO was at mAP50 0.494 and mAP50-95 0.273 (`results_complete.csv`), close to Faster R-CNN's 0.498 and 0.263 at the same point. Longer Faster R-CNN runs restarted the learning rate at each 8-hour Great Lakes job and ended lower (0.254), so the 11-epoch model is the reported one.
- **Night is the hardest condition for YOLO and RT-DETR** on mAP50-95; for Faster R-CNN, snow and night are tied.

## Inference time (same GPU, same scope)

Measured by `speed_benchmark/bench_speed.py` (job log and `speed_results.json` in the same folder): all three on one A100 80GB MIG 3g.40gb slice, FP16, 640 input, 256 BDD100K val images, median per image. The timer covers a decoded image in host memory through host-to-device copy, each model's own preprocessing, forward, postprocessing (decoding, NMS for YOLO and Faster R-CNN) and boxes back on the host. Faster R-CNN uses the trained 11-epoch weights; YOLO11s and RT-DETR-L use the public COCO checkpoints of the same architectures (trained BDD checkpoints are in private scratch folders), which time the same apart from an 80-class head.

| ms/image (confidence 0.25) | YOLO11s | RT-DETR-L | Faster R-CNN |
|---|---:|---:|---:|
| Batch 1 (latency) | **8.5** | 29.9 | 20.2 |
| Batch 16 (throughput) | **2.4** | 6.7 | 12.5 |

At confidence 0.001 (the mAP setting) the numbers move by under 1 ms. At batch 16 the order is YOLO, RT-DETR, Faster R-CNN, with YOLO about 2.8x faster than RT-DETR and 5.2x faster than Faster R-CNN (the earlier 1.3 vs 12.3 ms looked like 9x because YOLO's figure was the forward pass alone). At batch 1 the GPU is underused and per-layer launch overhead dominates, so RT-DETR-L, with many small transformer kernels, is slowest; Ultralytics' own split puts 29.8 of its 30 ms in the forward pass. The earlier per-pipeline figures (YOLO 1.3 ms forward only, RT-DETR 9.4 ms unrecorded scope, Faster R-CNN 12.3 ms) should not be compared with each other.

## Charts

- [`graphs/overall_metrics.png`](graphs/overall_metrics.png): overall precision, recall, mAP50, mAP50-95.
- [`graphs/condition_metrics.png`](graphs/condition_metrics.png): the four metrics by condition.
- [`graphs/inference_time.png`](graphs/inference_time.png): same-GPU benchmark, batch 1 and batch 16.
- [`graphs/faster_rcnn_confusion_by_condition.png`](graphs/faster_rcnn_confusion_by_condition.png): Faster R-CNN confusion matrices from its Ultralytics-style evaluation, column-normalized like the YOLO (`results/yolo/yolo_deliverables/condition_evaluation/<condition>/`) and RT-DETR (`results/rtdetr_bdd/condition_evaluation/<condition>/`) matrices.

## Older files in this folder (pretrained models, different standard)

`all_model_comparison.csv`, `combined_model_results.csv`, `summary_fasterRCNN.json`, `summary_rtdetr.json` and the `*_by_condition.png` charts come from `compare_models.py`. Their Faster R-CNN and RT-DETR rows are the **pretrained** COCO models from November, scored with the team code on 400 images per condition from the shared 1,600 list (`Dataset/subsets/shared_val.csv`), with conditions night/clear/rain/other; only the YOLO rows are the trained model on full val. Use them only as a pretrained baseline, not next to the tables above. `evaluation_curves.py` and `confusion_matrix.py` also read the pretrained RT-DETR (`results/rtdetr/`). The team-format Faster R-CNN files (`results/faster_rcnn_finetuned/`, ground truth linked per box for the adaptive policy) are scored the same way as the pretrained models and are likewise not comparable with the tables above.
