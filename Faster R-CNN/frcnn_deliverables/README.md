# Faster R-CNN fine-tuned on BDD100K (matched to YOLO11s)

This folder mirrors `YOLO/yolo_deliverables/` so the two models can be compared directly. Faster R-CNN is fine-tuned in the same configuration as Victoria's YOLO11s (the "YOLO11s Training Configuration" tab in the team notes doc) and scored with the same metric code.

## What matches

| | YOLO11s | Faster R-CNN |
|---|---|---|
| Start | COCO-pretrained | COCO-pretrained torchvision ResNet-50-FPN v2, new 10-class head |
| Train data | BDD100K train, 70,000 images, 10 classes | same |
| Ground truth | her YOLO labels (185,526 val boxes) | official labels, boxes clipped to the image, zero-area boxes dropped: 185,526 val boxes, identical `metadata_val.csv` |
| Input | 640 | long side 640 (1280x720 runs at 640x360) |
| Batch, lr0, weight decay, seed | 16, 0.01, 0.0005, 42 | same; deterministic cuDNN, AMP, 8 workers, patience 10, checkpoint every epoch |
| Hardware | Great Lakes A100 MIG 3g.40gb | same partition (`gpu_mig40`) |
| Subsets | clear, rainy, snowy, night from her `create_eval_subsets.py` | same lists (5,346 / 738 / 769 / 3,929 images) |
| Metrics | Ultralytics 8.4.218 `model.val()` | the same version's matching and AP code, ported in `scripts/common.py`; checked to agree to 6 decimals with Ultralytics 8.4.218 on the same predictions |

## What differs, and why

- **Epochs.** 11, against YOLO11s's 50. Faster R-CNN takes about 28 min per epoch on the A100 MIG slice (about 10x YOLO11s), and one Great Lakes course job is capped at 8 hours including evaluation. At equal epochs the two are close: YOLO11s at its epoch 11 scored mAP50 0.494 / mAP50-95 0.273, Faster R-CNN 0.498 / 0.263. A longer continuation run is in progress.
- **Optimizer.** SGD with Nesterov momentum 0.937 and Ultralytics' linear decay to lr0 x 0.01. MuSGD exists only inside Ultralytics.
- **Augmentation.** Horizontal flip only. Mosaic and HSV jitter belong to the YOLO training pipeline.
- **Warmup.** 1,000 iterations instead of 3 epochs.
- **Speed.** Measured as hers was (forward pass at batch 16 on the same GPU type), but Faster R-CNN's forward includes its own resize and NMS. `speed.json` also gives batch 1, the team rule.

## Note on the subsets

Her subsets overlap. "clear" means weather = clear at any time of day, so 3,274 of the 5,346 clear images are night images. `team_condition_results.csv` adds disjoint subsets (night, then rainy, snowy, clear daytime, other) and the team's 1,600-image and snow lists, scored on all 10 classes and on the 8 headline classes.

## Results (11 epochs, Great Lakes job 134955)

| condition | mAP50 | mAP50-95 | YOLO11s mAP50 | YOLO11s mAP50-95 |
|---|---|---|---|---|
| clear | 0.483 | 0.255 | 0.519 | 0.291 |
| rainy | 0.504 | 0.268 | 0.527 | 0.301 |
| snowy | 0.474 | 0.244 | 0.498 | 0.280 |
| night | 0.476 | 0.244 | 0.515 | 0.284 |

Speed: 12.3 ms/image at batch 16 (YOLO11s 1.3), 20.6 ms/image at batch 1. `raw_predictions.json.gz` (35 MB, every box at conf 0.001) is kept off git; ask Karthik for it.

## Files for the team

`results/faster_rcnn_finetuned/` holds the same files as the other tracks, all joined on `image_id`: `predictions.json` (10,000 val images, score 0.25 and up, 10 classes), `ground_truth.json` (each image's condition, weather, time of day, shared/snow membership, labeled objects with their matched prediction or null, and false alarms), `predictions_lowconf.json` (shared 1,600 + snow 400 at score 0.001 and up, for mAP), and `summary.json`, `condition_comparison.json`, `confusion/` scored by the team's code. Regenerate them with `python "Faster R-CNN/finetuned_team_files.py"`; `slurm/sync_stage.py` does this whenever a stage replaces the predictions. `results/faster_rcnn_finetuned_42ep/` has the same files for the latest run (42 epochs, best epoch of the merged stage b), built with `FRCNN_OUT=results/faster_rcnn_finetuned_42ep FRCNN_EVAL=<its condition_evaluation dir> python "Faster R-CNN/finetuned_team_files.py"`.

## Continuation stages

Each stage starts from the previous best weights with a fresh lr schedule (warm restart) sized to one Great Lakes job. The deliverables hold the best stage so far; `training/results_full_history.csv` has every epoch.
- Stage a: 13 epochs (total 24), val mAP50 0.496, mAP50-95 0.262 (kept previous, 0.263)
- Stage b: 18 epochs (total 42), val mAP50 0.481, mAP50-95 0.254 (kept previous, 0.263)

**Clean 50-epoch run (2026-12-08, jobs 481267-481270).** One linear schedule from COCO (lr0 0.01 to 0.000298 at epoch 50, patience 50) across four chained jobs, no warm restarts. Best epoch 46: val mAP50 0.487, mAP50-95 0.2556, below the 11-epoch 0.2633, so the 11-epoch weights stay the deliverable. Per condition (mAP50-95): clear 0.246, rainy 0.264, snowy 0.238, night 0.234. At this setup Faster R-CNN saturates near 0.26 by about 11 epochs; extra epochs at a slower decay do not close the gap to YOLO11s. Curve in `training/results_50ep_history.csv`, per-condition table in `training/condition_results_50ep.csv`, team-schema files in `results/faster_rcnn_finetuned_50ep/`.

## Layout

- `scripts/common.py`: classes, dataset, model, Ultralytics-equivalent metrics
- `scripts/prepare_bdd100k.py`: converts the official labels and writes the subsets
- `scripts/train.py`: fine-tuning; resumes, and stops cleanly before the 8 h limit
- `scripts/evaluate_conditions.py`: `infer` (GPU) then `score` (CPU)
- `scripts/generate_plots.py`: training plots and condition graphs; puts YOLO11s alongside when her CSV is present
- `slurm/`: Great Lakes scripts for the course account (`rob535_navarch565_f26_class`)
- `training/`: `results.csv`, `args.json`, `plots/` (after the run)
- `condition_evaluation/`: `condition_results.csv` (her columns), `team_condition_results.csv`, `per_class_ap.csv`, a confusion matrix per condition, `success_failure_analysis/`, `graphs/`, `speed.json`
- `../../results/faster_rcnn_finetuned/predictions.json`: team-schema boxes with score 0.25 or higher

## Running on Great Lakes

```
git clone https://github.com/kinidiya/weather-adaptive-point-pillars ~/weather-adaptive-point-pillars
cd ~/weather-adaptive-point-pillars/"Faster R-CNN"/frcnn_deliverables/slurm
bash setup_env.sh          # once, on the login node
# from the Mac: scp Dataset/raw/bdd100k_labels.zip to $WORK (path in prepare_data.sbatch)
bash submit.sh data        # reuses a BDD100K copy in shared_data if there is one, else downloads 5.3 GB
bash submit.sh smoke       # 1 h; read img/s from the log to choose EPOCHS
bash submit.sh train 10 3  # 10 epochs across up to 3 chained 8 h jobs
bash submit.sh eval        # writes condition_evaluation/ and training/ here
```

Weights stay in `$WORK/runs/` on scratch (`*.pt` is gitignored).
