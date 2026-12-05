#!/bin/bash
#SBATCH --job-name=frcnn_eval
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu_mig40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
# Evaluates weights/best.pt (or WEIGHTS=...) on all 10,000 val images and writes
# condition_evaluation/ in the repo, matching YOLO/yolo_deliverables.
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"   # submit from this folder via submit.sh
module load python/3.11.5
source "$VENV/bin/activate"
cd "$SCRIPTS"
python evaluate_conditions.py all --data "$DATA" --images "$IMAGES" \
  --weights "${WEIGHTS:-$RUN/weights/best.pt}" --out "$DELIV/condition_evaluation"
mkdir -p "$DELIV/training"
cp "$RUN/results.csv" "$RUN/args.json" "$DELIV/training/"
python generate_plots.py --run "$RUN" --deliverables "$DELIV"
