#!/usr/bin/env bash
set -euo pipefail
MODE="${1:-gpu}"
if [[ "$MODE" != gpu && "$MODE" != cpu ]]; then
  echo "Usage: bash experiments/bootstrap_followup.sh [gpu|cpu]"
  exit 2
fi
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "$MODE" == gpu ]]; then
  nvidia-smi
fi
# Reuse GPU torch from a preconfigured VM while keeping other packages isolated.
python3 -m venv --system-site-packages "$REPO_ROOT/.venv-followup"
source "$REPO_ROOT/.venv-followup/bin/activate"
python -m pip install --upgrade pip
if ! python -c 'import torch' >/dev/null 2>&1; then
  if [[ "$MODE" == gpu ]]; then
    # cu130 matches the reference L4 environment; requires a compatible NVIDIA driver.
    python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu130
  else
    python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cpu
  fi
fi
python -m pip install -r "$REPO_ROOT/experiments/requirements-followup.txt"
python -c 'import torch, transformers; print("torch",torch.__version__,"transformers",transformers.__version__,"CUDA",torch.cuda.is_available())'
if [[ "$MODE" == gpu ]]; then
  python -c 'import torch; assert torch.cuda.is_available(), "GPU unavailable; check driver/PyTorch build before training"; print(torch.cuda.get_device_name(0))'
fi
cd "$REPO_ROOT/experiments"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q tests
echo "Setup finished. Activate with: source $REPO_ROOT/.venv-followup/bin/activate"
