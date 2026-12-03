#!/bin/bash
#SBATCH --job-name=frcnn_smoke
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu_mig40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
# One short epoch on 2,000 train images and 500 val images: checks the pipeline
# and prints img/s, which sets --epochs for the full run.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"   # submit from this folder via submit.sh
module load python/3.11.5
source "$VENV/bin/activate"
nvidia-smi
cd "$SCRIPTS"
python train.py --data "$DATA" --images "$IMAGES" --run "$WORK/runs/smoke" \
  --epochs 1 --limit-train 2000 --val-limit 500 --warmup-iters 50 --log-every 10
