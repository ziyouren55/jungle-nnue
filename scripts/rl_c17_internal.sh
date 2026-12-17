#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
dir=artifacts/runs/rl-c17/internal-v2
case "${1:-status}" in
 start|resume)
   mkdir -p "$dir"
   if test -f "$dir/summary.json"; then echo 已复核; exit 0; fi
   tmux new-session -d -s nnue-c17-internal -c "$PWD" "bash scripts/rl_c17_internal.sh run >> $dir/run.log 2>&1";;
 run|verify|smoke) exec "$py" -Bu -m jungle_nnue.c17_eval "$1";;
 status) if test -f "$dir/status.json"; then cat "$dir/status.json"; else echo 尚未开始; fi
         if test -f "$dir/summary.json"; then cat "$dir/summary.json"; fi;;
 pause) touch "$dir/STOP";;
 *) exit 2;;
esac
