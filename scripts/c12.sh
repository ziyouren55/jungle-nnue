#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d artifacts/worktrees/wsl-c12 ]; then cd artifacts/worktrees/wsl-c12; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=../../envs/wsl-cuda-train/bin/python
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-c12 2>/dev/null; then echo '已在运行'; exit 0; fi
    out=artifacts/runs/rl-c12/20261214-v1
    mkdir -p "$out"
    if [ -f "$out/archive.done.json" ]; then echo '已归档'; exit 0; fi
    tmux new-session -d -s nnue-c12 -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $PY -Bu -m jungle_nnue.c12_control run >> $out/run.log 2>&1"
    ;;
  status|pause) exec "$PY" -B -m jungle_nnue.c12_control "${1:-status}";;
  *) echo 'start | status | pause | resume'; exit 2;;
esac
