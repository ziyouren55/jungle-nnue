#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
dir=artifacts/runs/engine-search/v2-baseline-v1
case "${1:-status}" in
 start|resume)
   mkdir -p "$dir"
   if test -f "$dir/accepted.json"; then echo 已完赛; exit 0; fi
   tmux new-session -d -s nnue-v2-screen -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_v2_screen run >> $dir/run.log 2>&1";;
 status|pause|verify) exec "$py" -Bu -m jungle_nnue.engine_v2_screen "${1:-status}";;
 *) exit 2;;
esac
