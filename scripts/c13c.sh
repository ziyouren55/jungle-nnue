#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d artifacts/worktrees/wsl-c13c ]; then cd artifacts/worktrees/wsl-c13c; fi
export C13_RETENTION=1 PYTHONPATH=src OMP_NUM_THREADS=1
PY=../../envs/wsl-cuda-train/bin/python
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-c13c 2>/dev/null; then echo '已在运行'; exit 0; fi
    out=artifacts/runs/rl-c13/20261215-c
    mkdir -p "$out"
    if [ -f "$out/C.done.json" ]; then echo '已归档'; exit 0; fi
    tmux new-session -d -s nnue-c13c -c "$PWD" "C13_RETENTION=1 PYTHONPATH=src OMP_NUM_THREADS=1 $PY -Bu -m jungle_nnue.c13_control run >> $out/run.log 2>&1"
    ;;
  watch) exec watch -n 3 "bash scripts/c13c.sh status";;
  status|pause) exec "$PY" -B -m jungle_nnue.c13_control "${1:-status}";;
  *) echo 'start | watch | status | pause | resume'; exit 2;;
esac
