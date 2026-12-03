#!/bin/bash
#SBATCH --job-name=frcnn_train
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu_mig40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=07:30:00
#SBATCH --output=%x-%j.log
# One job does everything: fine-tune (epochs sized after epoch 1 to fit FIT_HOURS),
# then evaluate and plot, so nothing waits in the queue twice.
# Outputs land in $RUN/out/ (same layout as frcnn_deliverables) and are copied into the repo after.
# Submit with: RUN=... PARTITION=... ACCUM=... bash submit.sh train EPOCHS
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"
module load python/3.11.5
source "$VENV/bin/activate"
nvidia-smi -L
cd "$SCRIPTS"
if [ ! -f "$RUN/DONE" ]; then
  python train.py --data "$DATA" --images "$IMAGES" --run "$RUN" --epochs "${EPOCHS:-12}" \
    --accum "${ACCUM:-1}" --resume --fit-hours "${FIT_HOURS:-5.9}" --max-hours 6.9
fi
[ -f "$RUN/DONE" ] || { echo "training not finished; resubmit to resume"; exit 0; }
OUT="$RUN/out"
mkdir -p "$OUT/training"
python evaluate_conditions.py all --data "$DATA" --images "$IMAGES" --weights "$RUN/weights/best.pt" \
  --out "$OUT/condition_evaluation" --team-out "$OUT/predictions.json"
cp "$RUN/results.csv" "$RUN/args.json" "$OUT/training/"
python generate_plots.py --run "$RUN" --deliverables "$OUT"
echo "ALL DONE: $OUT"
