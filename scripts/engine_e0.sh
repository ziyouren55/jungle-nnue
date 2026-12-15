#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d artifacts/worktrees/wsl-engine-e0 ]; then cd artifacts/worktrees/wsl-engine-e0; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
py=../../envs/wsl-cuda-train/bin/python
dir=artifacts/runs/engine-search/e0-v1
case "${1:-status}" in
  start|resume)
    if tmux has-session -t =nnue-e0 2>/dev/null; then echo '已有 E0 进程'; exit 0; fi
    mkdir -p "$dir"
    if [ -f "$dir/summary.json" ]; then echo '已生成汇总，请用 verify 复核'; exit 0; fi
    tmux new-session -d -s nnue-e0 -c "$PWD" "PYTHONPATH=src OMP_NUM_THREADS=1 $py -Bu -m jungle_nnue.engine_baseline run >> $dir/run.log 2>&1"
    ;;
  watch) exec watch -n 3 "bash scripts/engine_e0.sh status";;
  pause|status|verify) exec "$py" -Bu -m jungle_nnue.engine_baseline "${1:-status}";;
  *) echo 'start | watch | status | pause | resume | verify'; exit 2;;
esac
