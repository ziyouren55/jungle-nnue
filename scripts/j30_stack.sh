#!/usr/bin/env bash
# J30 Stack historical roots only. No production or training targets.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export J30_INT_RUN=paths-v1
PY="$PWD/artifacts/envs/wsl-cuda-train/bin/python"
R="$PWD/artifacts/runs/rl-j30-stack/20261223-v1/parallel-v1"
case "${1:-status}" in
    status)
        if [[ -f "$R/gate.json" ]]; then echo '正确性检查已有记录'; fi
        if [[ -f "$R/STATE.json" ]]; then cat "$R/STATE.json"; echo; else echo '未开始计时'; fi
        if [[ -f "$R/review.json" ]]; then cat "$R/review.json"; echo; fi
        exit 0 ;;
    resume|check|report) ;;
    *) echo 'usage: scripts/j30_stack.sh status|resume|check|report' >&2; exit 2 ;;
esac
mkdir -p "$R"
exec 9>"$R/run.lock"
flock -n 9 || { echo '已有 J30 Stack 实验进程' >&2; exit 1; }
case "$1" in
    resume)
        "$PY" -B -u -m jungle_nnue.j30_stack.gate
        "$PY" -B -u -m jungle_nnue.j30_stack.speed ;;
    check)
        "$PY" -B -c 'from jungle_nnue.j30_stack.speed import timing
_, _, docs = timing()
print("Verified", len(docs), "paired blocks")' ;;
    report)
        "$PY" -B -u -m jungle_nnue.j30_stack.report ;;
esac

