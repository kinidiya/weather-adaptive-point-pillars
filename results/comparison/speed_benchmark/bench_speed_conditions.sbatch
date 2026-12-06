#!/bin/bash
#SBATCH --job-name=speed_cond
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu_mig40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24g
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.log
# Same-GPU, same-scope timing of the three trained-model architectures (see bench_speed.py).
# Submit from this folder: sbatch bench_speed.sbatch
set -euo pipefail
source "${HOME}/weather-adaptive-point-pillars/Faster R-CNN/frcnn_deliverables/slurm/env.sh"
module load python/3.11.5
source "$VENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi -L
python bench_speed.py --images "$IMAGES/val" \
    --frcnn "$WORK/runs/frcnn_mig40/weights/best.pt" \
    --scripts "$SCRIPTS" --subsets "$DATA/subsets.json" --out speed_by_condition.json
echo "BENCH DONE"
