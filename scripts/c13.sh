#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d artifacts/worktrees/wsl-c13 ]; then cd artifacts/worktrees/wsl-c13; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=../../envs/wsl-cuda-train/bin/python
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-c13 2>/dev/null; then echo '已在运行'; exit 0; fi
    out=artifacts/runs/rl-c13/20261215-v1
    mkdir -p "$out"
    if [ -f "$out/archive.done.json" ]; then echo '已归档'; exit 0; fi
    tmux new-session -d -s nnue-c13 -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $PY -Bu -m jungle_nnue.c13_control run >> $out/run.log 2>&1"
    ;;
  watch) exec watch -n 3 "bash scripts/c13.sh status";;
  status|pause) exec "$PY" -B -m jungle_nnue.c13_control "${1:-status}";;
  *) echo 'start | watch | status | pause | resume'; exit 2;;
esac
