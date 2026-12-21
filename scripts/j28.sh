#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
d=artifacts/runs/rl-j28/20261221-v1
mkdir -p "$d"
case "${1:-status}" in
  all|resume)
    tmux new-session -d -s jungle-j28 -c "$PWD" "bash scripts/j28.sh worker $1 >> $d/run.log 2>&1" ;;
  stop) exec artifacts/envs/wsl-cuda-train/bin/python -B scripts/j28.py STOP ;;
  worker|STOP|status|verify)
    exec artifacts/envs/wsl-cuda-train/bin/python -B -u scripts/j28.py "${2:-$1}" ;;
  *) exit 2 ;;
esac
