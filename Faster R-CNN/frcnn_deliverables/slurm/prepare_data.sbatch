#!/bin/bash
#SBATCH --job-name=frcnn_data
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
# Downloads the BDD100K images (5.3 GB) and converts the labels.
# Before submitting, copy the labels zip from your Mac:
#   scp Dataset/raw/bdd100k_labels.zip <uniqname>@greatlakes-xfer.arc-ts.umich.edu:/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/<uniqname>/rob535_frcnn/
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env.sh"   # submit from this folder via submit.sh

cd "$WORK"
mkdir -p "$WORK"
# The course asks groups not to duplicate datasets: reuse a BDD100K copy in shared_data if one exists.
if [ ! -d "$IMAGES/train" ]; then
  FOUND=$(find "$SHARED" -maxdepth 6 -type d -path '*100k/train' 2>/dev/null | head -1 || true)
  if [ -n "$FOUND" ] && [ -d "$(dirname "$FOUND")/val" ]; then
    echo "using shared copy: $(dirname "$FOUND")"
    ln -sfn "$(dirname "$FOUND")" "$IMAGES"
  fi
fi
if [ ! -d "$IMAGES/train" ]; then
  [ -f bdd100k_images_100k.zip ] || wget -q --show-progress -O bdd100k_images_100k.zip http://dl.yf.io/bdd100k/bdd100k_images_100k.zip
  unzip -q -o bdd100k_images_100k.zip -x '*/test/*'
  TRAIN_DIR=$(find "$WORK" -type d -path '*100k/train' -not -path "$IMAGES/*" | head -1)
  ln -sfn "$(dirname "$TRAIN_DIR")" "$IMAGES"
fi
echo "train images: $(ls "$IMAGES/train" | wc -l)   val images: $(ls "$IMAGES/val" | wc -l)"
module load python/3.11.5
until [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c "import torch" 2>/dev/null; do sleep 60; done  # setup_env.sh may still be running
source "$VENV/bin/activate"
cd "$SCRIPTS"
python prepare_bdd100k.py --labels "$WORK/bdd100k_labels.zip" --out "$DATA"
