#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d artifacts/worktrees/wsl-engine-e6-external ]; then cd artifacts/worktrees/wsl-engine-e6-external; fi
export PYTHONPATH=src OMP_NUM_THREADS=1
if [ -x ../../envs/wsl-cuda-train/bin/python ]; then py=../../envs/wsl-cuda-train/bin/python; else py=artifacts/envs/wsl-cuda-train/bin/python; fi
if [ "$#" -eq 0 ]; then set -- status; fi
exec "$py" -B -m jungle_nnue.engine_simd_external "$1"
