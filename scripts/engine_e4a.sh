#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d artifacts/worktrees/wsl-engine-e4a ]; then cd artifacts/worktrees/wsl-engine-e4a; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
if [ -x ../../envs/wsl-cuda-train/bin/python ]; then py=../../envs/wsl-cuda-train/bin/python; else py=artifacts/envs/wsl-cuda-train/bin/python; fi
out=artifacts/runs/engine-search/e4a-v1
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-e4a 2>/dev/null; then echo 'E4a已在运行'; exit 0; fi
    mkdir -p "$out"
    tmux new-session -d -s nnue-e4a -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_direct_den_trial run >> $out/run.log 2>&1"
    ;;
  verify|status|pause) exec "$py" -B -m jungle_nnue.engine_direct_den_trial "${1:-status}";;
  watch) exec watch -n 3 "bash scripts/engine_e4a.sh status";;
  *) echo 'start | resume | status | pause | watch | verify'; exit 2;;
esac
