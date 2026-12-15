#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d artifacts/worktrees/wsl-engine-e1b-screen-v2 ]; then cd artifacts/worktrees/wsl-engine-e1b-screen-v2; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
if [ -x ../../envs/wsl-cuda-train/bin/python ]; then py=../../envs/wsl-cuda-train/bin/python; else py=artifacts/envs/wsl-cuda-train/bin/python; fi
out=artifacts/runs/engine-search/e1b-screen-v2
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-e1b-screen-v2 2>/dev/null; then echo 'E1b 复验已在运行'; exit 0; fi
    mkdir -p "$out"
    tmux new-session -d -s nnue-e1b-screen-v2 -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_native_screen run >> $out/run.log 2>&1"
    ;;
  status|pause|verify) exec "$py" -B -m jungle_nnue.engine_native_screen "${1:-status}";;
  watch) exec watch -n 3 "bash scripts/engine_e1b_screen.sh status";;
  *) echo 'start | resume | status | pause | watch | verify'; exit 2;;
esac
