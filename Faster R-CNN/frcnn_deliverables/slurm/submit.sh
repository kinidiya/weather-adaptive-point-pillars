#!/bin/bash
# From this folder on Great Lakes:
#   bash submit.sh data                 download/link images, convert labels (CPU)
#   bash submit.sh smoke                1 h GPU check; prints img/s to size the run
#   bash submit.sh train EPOCHS JOBS    JOBS chained 8 h jobs (default 10 epochs, 3 jobs)
#   AFTER=<jobid> bash submit.sh train  same, starting only after that job succeeds
#   bash submit.sh eval                 score best.pt, write condition_evaluation/
# The account is set inside each .sbatch file.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  data)  sbatch prepare_data.sbatch ;;
  smoke) sbatch smoke_test.sbatch ;;
  train)
    EPOCHS="${2:-12}"; JOBS="${3:-1}"
    PART=${PARTITION:+--partition=$PARTITION}   # PARTITION=gpu runs on V100s instead of gpu_mig40
    DEP=${AFTER:+--dependency=afterok:$AFTER}   # AFTER=<jobid> waits for that job (e.g. the smoke test) to succeed
    id=$(sbatch --parsable $PART $DEP --export=ALL,EPOCHS="$EPOCHS" train.sbatch); echo "train job 1: $id"
    for i in $(seq 2 "$JOBS"); do
      id=$(sbatch --parsable $PART --dependency=afterany:"$id" --export=ALL,EPOCHS="$EPOCHS" train.sbatch)
      echo "train job $i: $id (starts after the previous one ends)"
    done ;;
  eval)  sbatch evaluate.sbatch ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
