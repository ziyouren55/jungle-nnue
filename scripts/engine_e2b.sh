#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
project_root="$PWD"
if [ -d artifacts/worktrees/wsl-engine-e2b ]; then cd artifacts/worktrees/wsl-engine-e2b; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
if [ -x ../../envs/wsl-cuda-train/bin/python ]; then py=../../envs/wsl-cuda-train/bin/python; else py=artifacts/envs/wsl-cuda-train/bin/python; fi
out=artifacts/runs/engine-search/e2b-v1
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-e2b 2>/dev/null; then echo 'E2b 已在运行'; exit 0; fi
    mkdir -p "$out"
    tmux new-session -d -s nnue-e2b -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_acc_trial run >> $out/run.log 2>&1"
    ;;
  verify)
    "$py" -B -m jungle_nnue.engine_acc_trial verify
    cd "$project_root/artifacts/worktrees/wsl-engine-e2b-profile"
    exec ../../envs/wsl-cuda-train/bin/python -B -m jungle_nnue.engine_native_profile verify
    ;;
  status|pause) exec "$py" -B -m jungle_nnue.engine_acc_trial "${1:-status}";;
  watch) exec watch -n 3 "bash scripts/engine_e2b.sh status";;
  *) echo 'start | resume | status | pause | watch | verify'; exit 2;;
esac
