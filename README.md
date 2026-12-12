# Evaluating the Robustness of Object Detection Models Under Adverse Weather Conditions

This project evaluates three object detection models—YOLO11s, Faster R-CNN, and RT-DETR-L—on the BDD100K dataset under clear, rainy, snowy, and nighttime conditions.


## Dataset

The BDD100K dataset is not included in this repository. The images and labels remain on the local machine used for training and evaluation.

`Dataset/raw/` contains the locally stored BDD100K files, including the image archive and extracted detection labels. The labels provide object annotations and environmental metadata, such as weather and time of day.

## Evaluation

The final evaluation uses the BDD100K validation set and condition-specific subsets:

- Clear: 5,346 images
- Rainy: 738 images
- Snowy: 769 images
- Nighttime: 3,929 images

These subsets are used to examine model performance under different environmental conditions. The condition categories are based on BDD100K's validation annotations.

**Note:** `Dataset/subsets/shared_val.csv`, which contains 400 images per condition, is an earlier evaluation sample and is not the basis for the final reported condition-specific results. `Dataset/subsets/all_val.csv` lists validation images with defined condition labels.

## Models and Results

The project compares three object detection architectures:

- **YOLO11s:** trained and evaluated using the Ultralytics framework.
- **Faster R-CNN:** trained and evaluated using Torchvision.
- **RT-DETR-L:** trained and evaluated using the Ultralytics framework.

The final report compares precision, recall, mAP, and inference time across the models and environmental conditions. Differences in training configurations, evaluation procedures, and runtime measurement conditions are documented in the report and should be considered when interpreting comparisons.

## Repository Contents

The repository contains project code, configuration files, selected evaluation outputs, and qualitative detection examples. Large dataset files, model checkpoints, and other generated artifacts may be excluded from version control and remain on the machines used to run the experiments.

See the project documentation and model-specific directories for implementation and execution details.
