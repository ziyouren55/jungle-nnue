#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ "${1:-status}" = verify ] && [ -d artifacts/worktrees/wsl-engine-e2b-confirm ]; then
  export PYTHONPATH=src OMP_NUM_THREADS=1
  exec artifacts/envs/wsl-cuda-train/bin/python -B scripts/verify_engine_e2b_confirm.py
fi
if [ -d artifacts/worktrees/wsl-engine-e2b-confirm ]; then cd artifacts/worktrees/wsl-engine-e2b-confirm; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
if [ -x ../../envs/wsl-cuda-train/bin/python ]; then py=../../envs/wsl-cuda-train/bin/python; else py=artifacts/envs/wsl-cuda-train/bin/python; fi
out=artifacts/runs/engine-search/e2b-confirm-v1
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-e2b-confirm 2>/dev/null; then echo 'E2b扩样复验已在运行'; exit 0; fi
    mkdir -p "$out"
    tmux new-session -d -s nnue-e2b-confirm -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_acc_confirm run >> $out/run.log 2>&1"
    ;;
  verify|status|pause) exec "$py" -B -m jungle_nnue.engine_acc_confirm "${1:-status}";;
  watch) exec watch -n 3 "bash scripts/engine_e2b_confirm.sh status";;
  *) echo 'start | resume | status | pause | watch | verify'; exit 2;;
esac
