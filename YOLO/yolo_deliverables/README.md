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
- `training/`: Model weights, training history, and training plots.
- `condition_evaluation/`: Condition-specific results, prediction visualizations, comparison graphs, and success/failure examples.

### Evaluation Results

| Condition | Precision | Recall | mAP50  | mAP50-95 |
|-----------|-----------|--------|--------|----------|
|   Clear   |  70.57%   | 47.53% | 51.91% |  29.13%  |
|   Rainy   |  75.97%   | 46.43% | 52.70% |  30.09%  |
|   Snowy   |  72.67%   | 45.21% | 49.80% |  28.05%  |
|   Night   |  69.92%   | 47.43% | 51.52% |  28.44%  |

Inference latency and FPS measurements, confusion matrices, and additional evaluation graphs are available in `condition_evaluation/condition_results.csv` and `condition_evaluation/graphs/`.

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
