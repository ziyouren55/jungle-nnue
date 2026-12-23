#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
P=$PWD
H="$P/artifacts/runs/rl-j30-final/20261223-v1"
X="$P/artifacts/runs/rl-j31-m4/20261224-g1-a"
W="$X/research"
Q="$W/runtime"
K="$HOME/J31-M4-20261224"
PY="$P/artifacts/envs/wsl-cuda-train/bin/python"
export PYTHONPATH="$H/frozen/src:$K:$Q" J30_FINAL_OUT="$H" J31_ROOT="$X" J30_INT_RUN=paths-v1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$H/frozen"
exec 9>"$W/lock"
flock -w 1800 9 || exit 1
test -s "$W/stages/LOCAL-1/complete.json"
test ! -e "$W/STOP"
"$PY" -B -u "$Q/profile31.py"
test ! -e "$W/STOP"
"$PY" -B -u "$Q/clockstudy.py"
test ! -e "$W/STOP"
"$PY" -B -u "$Q/shadow.py"
echo WSL_DIAGNOSTICS_DONE
