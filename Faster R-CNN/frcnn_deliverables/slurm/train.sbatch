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
# Continuation: RUN=<new run> INIT=<old run>/weights/best.pt FIT_HOURS=0 bash submit.sh train 39 3
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"
# A spare chained job after a finished run exits at once instead of re-running evaluation.
if [ -f "$RUN/out/ALL_DONE" ]; then echo "already finished: $RUN/out/ALL_DONE"; exit 0; fi
echo "run $RUN account ${SLURM_JOB_ACCOUNT:-?} epochs ${EPOCHS:-12} lr0 ${LR0:-default} patience ${PATIENCE:-10} fit_hours ${FIT_HOURS:-0} init ${INIT:-none}"
module load python/3.11.5
source "$VENV/bin/activate"
nvidia-smi -L
cd "$SCRIPTS"
# FINISH_BY="YYYY-MM-DD HH:MM": size the run so training ends by then (evaluation adds about 6 min)
if [ -n "${FINISH_BY:-}" ]; then
  FIT_HOURS=$(python -c "import time,datetime as d; t=d.datetime.strptime('$FINISH_BY','%Y-%m-%d %H:%M').timestamp(); print(round(max(0.3,(t-time.time())/3600),2))")
  echo "finish by $FINISH_BY -> fit hours $FIT_HOURS"
fi
if [ ! -f "$RUN/DONE" ]; then
  python train.py --data "$DATA" --images "$IMAGES" --run "$RUN" --epochs "${EPOCHS:-12}" \
    --accum "${ACCUM:-1}" --resume --fit-hours "${FIT_HOURS:-0}" --max-hours "${MAX_HOURS:-6.9}" \
    --patience "${PATIENCE:-10}" \
    ${INIT:+--init-weights "$INIT"} ${LR0:+--lr0 "$LR0"} ${WARMUP:+--warmup-iters "$WARMUP"} \
    ${LIMIT_TRAIN:+--limit-train "$LIMIT_TRAIN"} ${VAL_LIMIT:+--val-limit "$VAL_LIMIT"}
fi
[ -f "$RUN/DONE" ] || { echo "training not finished; resubmit to resume"; exit 0; }
OUT="$RUN/out"
if [ -n "${SKIP_EVAL:-}" ]; then mkdir -p "$OUT"; touch "$OUT/ALL_DONE"; echo "SKIP_EVAL: done"; exit 0; fi
mkdir -p "$OUT/training"
python evaluate_conditions.py all --data "$DATA" --images "$IMAGES" --weights "$RUN/weights/best.pt" \
  --out "$OUT/condition_evaluation" --team-out "$OUT/predictions.json"
cp "$RUN/results.csv" "$RUN/args.json" "$OUT/training/"
python generate_plots.py --run "$RUN" --deliverables "$OUT"
touch "$OUT/ALL_DONE"
echo "ALL DONE: $OUT"
