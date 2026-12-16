#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export C14_PHASE=expand PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
dir=artifacts/runs/rl-c14/expand-v1
case "${1:-status}" in
 start|resume)
   mkdir -p "$dir"
   if test -f "$dir/summary.json"; then echo 已复核; exit 0; fi
   tmux new-session -d -s nnue-c14-c -c "$PWD" "bash scripts/rl_c14_expand.sh run >> $dir/run.log 2>&1";;
 run)
   "$py" -Bu -m jungle_nnue.c14_budget run
   if grep -q '"state": "completed"' "$dir/status.json"; then
      exec "$py" -Bu -m jungle_nnue.c14_budget verify
   fi;;
 status|pause|verify) exec "$py" -Bu -m jungle_nnue.c14_budget "${1:-status}";;
 *) exit 2;;
esac
