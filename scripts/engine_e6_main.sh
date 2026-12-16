#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
study="${2:-m1}"
case "$study" in m1|h0) ;; *) echo 'model must be m1 or h0'; exit 2;; esac
if [ -d "artifacts/worktrees/wsl-engine-e6-$study" ]; then cd "artifacts/worktrees/wsl-engine-e6-$study"; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
if [ -x ../../envs/wsl-cuda-train/bin/python ]; then py=../../envs/wsl-cuda-train/bin/python; else py=artifacts/envs/wsl-cuda-train/bin/python; fi
exec "$py" -Bu -m jungle_nnue.engine_simd_confirm "${1:-status}" "configs/experiments/engine-search/e6-$study.json"
