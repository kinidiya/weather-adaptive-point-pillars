#!/bin/bash
# Run once on a login node: bash setup_env.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
module load python/3.11.5
mkdir -p "$WORK"
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # same CUDA build as Victoria (torch 2.11.0+cu128)
pip install "numpy<2" pillow matplotlib
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
