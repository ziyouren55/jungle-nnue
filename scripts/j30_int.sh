#!/usr/bin/env bash
# J30-INT historical roots only. No selfplay, matches, training or promotion.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="$PWD/artifacts/envs/wsl-cuda-train/bin/python"
D="$PWD/artifacts/runs/rl-j30-int/20261223-v1"
KIT="$D/J30-INT-20261223"
R="$D/${J30_INT_RUN:-paths-v1}"
case "${1:-status}" in
    status)
        if [[ -f "$R/STATE.json" ]]; then cat "$R/STATE.json"; echo; else echo '未开始计时'; fi
        if [[ -f "$R/gate.json" ]]; then echo '正确性检查已有记录'; fi
        if [[ -f "$R/selection.json" ]]; then echo '主档选路已有记录'; fi
        if [[ -f "$R/extra.json.gz.receipt" ]]; then echo '恢复测试和样例已有记录'; fi
        if [[ -f "$R/J30-INT-paths-review-20261223.zip" ]]; then echo "$R/J30-INT-paths-review-20261223.zip"; fi
        exit 0 ;;
    resume|check|report) ;;
    *) echo 'usage: scripts/j30_int.sh status|resume|check|report' >&2; exit 2 ;;
esac
mkdir -p "$R"
exec 9>"$R/run.lock"
flock -n 9 || { echo '已有 J30-INT 实验进程' >&2; exit 1; }
run_module() { "$PY" -B -u -m "jungle_nnue.j30_int.$1"; }
case "$1" in
    resume)
        "$PY" -B -c 'from jungle_nnue.j30_int.base import REF'
        for group in G1 E; do
            "$PY" -B "$KIT/tools/prepare.py" --repo "$PWD" --out "$D/oracles" --group "$group"
        done
        run_module gate
        run_module speed
        run_module post
        run_module memory ;;
    check) run_module post
        run_module memory ;;
    report) run_module report ;;
esac

