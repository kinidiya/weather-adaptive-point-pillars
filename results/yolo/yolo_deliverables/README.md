# ROB 535 Final Project
## Evaluating the Robustness of Object Detection Models Under Adverse Weather Conditions

### Overview
This project evaluates YOLO11s object detection performance on the BDD100K dataset across four environmental conditions:
- Clear
- Night
- Rainy
- Snowy

### Directory Structure
- `configs/`: Dataset configuration files and validation metadata.
- `scripts/`: Evaluation, dataset preparation, and plotting scripts.
- `training/`: Training configuration, history, and training plots.
- `condition_evaluation/`: Condition-specific results, prediction visualizations, comparison graphs, and success/failure examples.

### Evaluation Results

| Condition | Precision | Recall | mAP50  | mAP50-95 |
|-----------|-----------|--------|--------|----------|
|   Clear   |  70.57%   | 47.53% | 51.91% |  29.13%  |
|   Rainy   |  75.97%   | 46.43% | 52.70% |  30.09%  |
|   Snowy   |  72.67%   | 45.21% | 49.80% |  28.05%  |
|   Night   |  69.92%   | 47.43% | 51.52% |  28.44%  |

Inference latency and FPS measurements, confusion matrices, and additional evaluation graphs are available in `condition_evaluation/condition_results.csv` and `condition_evaluation/graphs/`.
Note that these subsets are based on different environmental metadata categories and are not necessarily mutually exclusive. In particular, nighttime images may also belong to a weather category.

### Qualitative Analysis

Visual inspection revealed recurring challenges involving missed pedestrians and small or distant objects, overlapping detections in crowded scenes, and lower confidence scores for difficult detections.


Selected successful and failed detection examples for all four conditions are available in `condition_evaluation/success_failure_analysis/`.

### Running the Evaluation

Install the required dependencies, including Ultralytics and PyTorch. Update dataset paths in the YAML files under `configs/` to match your local BDD100K dataset location.

Run the evaluation script:

```bash
python scripts/evaluate_conditions.py
```


### **YOLO11s Training Configuration**
**Dataset**
- Dataset: BDD100K
- Training split: 70,000 images
- Validation split: 10,000 images
- Training annotations: 1,288,010 bounding boxes
- Validation annotations: 185,526 bounding boxes
- Number of classes: 10
- Dataset fraction: 1.0 (100% of training data)

**Model and Environment**
- Architecture: YOLO11s
- Framework: Ultralytics 8.4.218
- PyTorch: 2.11.0+cu128
- GPU: NVIDIA A100 (MIG 3g.40gb)
- Platform: University of Michigan Great Lakes
- Image size: 640 × 640
- Batch size: 16
- Epochs: 50
- Optimizer: MuSGD
- Initial learning rate: 0.01
- Weight decay: 0.0005
- Random seed: 42
- Deterministic training: Enabled
- Mixed precision (AMP): Enabled
- Pretrained weights: Enabled
- Number of workers: 8
- Checkpoint saving: Every epoch

**Evaluation**

The same trained YOLO11s model was evaluated on:
- Full validation set
- Clear subset
- Rainy subset
- Snowy subset
- Night subset

Evaluation metrics:
- Precision
- Recall
- mAP@50
- mAP@50–95


## Reproducing the YOLO11s Experiments

The following steps describe the dataset preparation, model training, evaluation, and analysis procedures used in this project.

### 1. Environment Setup

Experiments were conducted on the University of Michigan Great Lakes HPC cluster using the following environment:

- Python 3.11.5
- PyTorch 2.11.0+cu128
- Ultralytics 8.4.218
- NVIDIA A100 MIG 3g.40gb GPU

Install the required dependencies:

```bash
pip install ultralytics==8.4.218
```

The PyTorch installation should match the CUDA environment available on the system.

### 2. Dataset Preparation

Download and organize the BDD100K dataset, including its images, bounding box annotations, and environmental metadata.

Prepare the object detection annotations in Ultralytics YOLO format.

The dataset contains:

- 70,000 training images
- 10,000 validation images
- 1,288,010 training bounding boxes
- 185,526 validation bounding boxes
- 10 object classes

Verify that the dataset configuration file in `configs/` references the correct image and label directories.

The dataset YAML file must be updated to reflect the local dataset paths before training or evaluation.

### 3. Model Training

Initialize YOLO11s using COCO-pretrained weights and train on the complete BDD100K training split.

Training configuration:

| Parameter | Value |
|---|---|
| Architecture | YOLO11s |
| Pretrained weights | YOLO11s COCO checkpoint |
| Epochs | 50 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Optimizer | MuSGD |
| Initial learning rate | 0.01 |
| Weight decay | 0.0005 |
| Dataset fraction | 1.0 |
| Workers | 8 |
| Random seed | 42 |
| Deterministic | True |
| AMP | True |
| Early stopping patience | 10 |
| Checkpoint saving | Every epoch |

The default Ultralytics augmentation pipeline was used.

Training outputs, including model checkpoints, training history, and performance plots, were saved under:

`bdd100k_runs/yolo11s_bdd100k-5/`

The final trained checkpoint was saved as:

`best_yolo11s_bdd100k_final.pt`

The checkpoint is not included in this repository. To reproduce the evaluation, users must obtain the checkpoint separately or train the model using the configuration described above.

The saved training arguments and epoch history can be used to inspect the completed experiment.

**Note:** The original training command and dataset paths should be taken from the saved training configuration and adjusted for the local environment.

### 4. Full Validation Evaluation

Evaluate the trained YOLO11s checkpoint on the BDD100K validation split.

The evaluation records:

- Precision
- Recall
- mAP@0.50
- mAP@0.50:0.95

The validation results and training history are retained in the training output directory.

### 5. Environmental Condition Evaluation

Use the BDD100K environmental metadata to identify validation images corresponding to four conditions:

| Condition | Number of Images |
|---|---:|
| Clear | 5,346 |
| Rainy | 738 |
| Snowy | 769 |
| Nighttime | 3,929 |

Run the condition-specific evaluation script:

```bash
python scripts/evaluate_conditions.py
```

Before running the script, verify that the dataset paths and trained checkpoint path are correctly configured.

The script evaluates the model on the available condition-specific subsets and records the corresponding detection metrics.

### 6. Performance Analysis

Use the generated evaluation results to examine model performance across environmental conditions.

The analysis includes:

- Precision and recall comparisons.
- mAP@0.50 and mAP@0.50:0.95 comparisons.
- Confusion matrices for each environmental condition.
- Precision-recall curves.
- F1-confidence curves.
- Representative successful and failed detections.

Evaluation summaries are stored in:

`condition_evaluation/`

Condition-specific metrics are available in:

`condition_evaluation/condition_results.csv`

Additional graphs are stored in:

`condition_evaluation/graphs/`

Representative successful and failed predictions are available in:

`condition_evaluation/success_failure_analysis/`

### 7. Inference Speed Benchmarking

Inference latency and throughput were measured on the Great Lakes NVIDIA A100 MIG GPU using FP16 precision.

Measurements were collected at batch sizes of 1 and 16 using 256 validation images.

The benchmark includes image transfer, preprocessing, model inference, and postprocessing.

**Important:** The YOLO11s inference-speed measurements were obtained using the public COCO-pretrained checkpoint rather than the BDD100K-trained checkpoint used for accuracy evaluation. Therefore, these measurements characterize the architecture under the benchmark settings and are not direct runtime measurements of the final trained model.

### 8. Reproducibility Notes

For reproducibility, use the saved training configuration, dataset YAML, and evaluation scripts. The trained model checkpoint is not included in this repository and must be obtained separately or regenerated by repeating the training procedure.

The random seed was set to 42 and deterministic training was enabled. However, exact numerical reproduction may depend on the software environment, GPU configuration, and dataset preparation.

The training history and performance plots are retained in the training directory. Condition-specific evaluation outputs and visualizations are stored separately.
