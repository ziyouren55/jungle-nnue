#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
project_root="$PWD"
if [ "${1:-status}" != verify ] && [ -d artifacts/worktrees/wsl-engine-e1b-screen-v2 ]; then
    exec bash "$project_root/scripts/engine_e1b_screen.sh" "${1:-status}"
fi
if [ -d artifacts/worktrees/wsl-engine-e1b ]; then cd artifacts/worktrees/wsl-engine-e1b; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
if [ -x ../../envs/wsl-cuda-train/bin/python ]; then py=../../envs/wsl-cuda-train/bin/python; else py=artifacts/envs/wsl-cuda-train/bin/python; fi
out=artifacts/runs/engine-search/e1b-v1
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-e1b 2>/dev/null; then echo 'E1b 已在运行'; exit 0; fi
    mkdir -p "$out"
    tmux new-session -d -s nnue-e1b -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_native_trial run >> $out/run.log 2>&1; if [ ! -f $out/STOP ] && [ -f $out/summary.json ]; then PYTHONPATH=src OMP_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_native_matches run >> $out/run.log 2>&1; fi"
    ;;
  verify)
    "$py" -B -m jungle_nnue.engine_native_trial verify
    if [ -d "$project_root/artifacts/worktrees/wsl-engine-e1b-screen-v2" ]; then
      exec bash "$project_root/scripts/engine_e1b_screen.sh" verify
    fi
    exec "$py" -B -m jungle_nnue.engine_native_matches verify
    ;;
  status|pause) exec "$py" -B -m jungle_nnue.engine_native_trial "${1:-status}";;
  watch) exec watch -n 3 "bash scripts/engine_e1b.sh status";;
  *) echo 'start | resume | status | pause | watch | verify'; exit 2;;
esac
