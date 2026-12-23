#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
d=artifacts/runs/rl-j28/20261221-v1
case "${1:-status}" in
  resume) exec tmux new-session -d -s jungle-j28 -c "$PWD" \
    "bash scripts/j28_migration.sh worker >> $d/run.log 2>&1" ;;
  worker) exec artifacts/envs/wsl-cuda-train/bin/python -B -u scripts/j28_migration.py resume ;;
  stop|status|verify) exec bash scripts/j28.sh "${1:-status}" ;;
  *) exit 2 ;;
esac
