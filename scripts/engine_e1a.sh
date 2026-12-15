#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d artifacts/worktrees/wsl-engine-e1 ]; then cd artifacts/worktrees/wsl-engine-e1; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
py=../../envs/wsl-cuda-train/bin/python
dir=artifacts/runs/engine-search/e1a-v1
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-e1a 2>/dev/null; then echo '已有 E1a 进程'; exit 0; fi
    mkdir -p "$dir"
    if [ -f "$dir/summary.json" ]; then echo '已生成汇总，请用 verify 复核'; exit 0; fi
    tmux new-session -d -s nnue-e1a -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_lookup_trial run >> $dir/run.log 2>&1"
    ;;
  watch) exec watch -n 3 "bash scripts/engine_e1a.sh status";;
  pause|status|verify) exec "$py" -Bu -m jungle_nnue.engine_lookup_trial "${1:-status}";;
  *) echo 'start | watch | status | pause | resume | verify'; exit 2;;
esac
