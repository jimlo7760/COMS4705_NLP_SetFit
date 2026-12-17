#!/usr/bin/env bash
# Usage: bash experiments/run_followup.sh early --shots 8 --seeds 11
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -f "$REPO_ROOT/.venv-followup/bin/activate" ]]; then
  source "$REPO_ROOT/.venv-followup/bin/activate"
fi
STAGE="${1:?Pass a stage: audit plan smoke early ce base-tune base-select base-final report lock-test test}"
shift
export PYTHONPATH="$REPO_ROOT/experiments${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$REPO_ROOT/results/followup_logs"
LOG_PATH="$REPO_ROOT/results/followup_logs/${STAGE}_$(date -u +%Y%m%dT%H%M%SZ).txt"
python -u -m setfit_study.followup --root "$REPO_ROOT" --stage "$STAGE" "$@" 2>&1 | tee "$LOG_PATH"
