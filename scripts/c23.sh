#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
d=artifacts/runs/rl-c23/20261220-v1
mkdir -p "$d"
case "${1:-status}" in
  prepare|all|resume|preflight|pilot|collect|train|match|verify|pack)
    tmux new-session -d -s jungle-c23 -c "$PWD" "bash scripts/c23.sh worker $1 >> $d/run.log 2>&1" ;;
  worker|STOP|status)
    exec artifacts/envs/wsl-cuda-train/bin/python -B -u -m jungle_nnue.c23 "${2:-$1}" ;;
  *) exit 2 ;;
esac
