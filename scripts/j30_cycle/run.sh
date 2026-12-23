#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:tests:scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
d=artifacts/runs/rl-j30-cycle/20261223-v1
py=artifacts/envs/wsl-cuda-train/bin/python
case "${1:-status}" in
  follow)
    mkdir -p "$d/misty"
    exec tmux new-session -d -s jungle-j30-cycle -c "$PWD" \
      "bash scripts/j30_cycle/run.sh await >> $d/run.log 2>&1" ;;
  await)
    prior=artifacts/runs/rl-j30-night/20261222-v1
    while test "$(date +%s)" -lt 1797981600 && ! test -e "$d/STOP"; do
      if grep -q ' N4 COMPLETE$' "$prior/NEXT.md" && test -s "$prior/archive.json"; then
        echo "Night run complete, starting independent night run"
        exec bash scripts/j30_cycle/run.sh worker
      fi
      if ! grep -q ' RUNNING$' "$prior/NEXT.md"; then echo "Night run requires review"; exit 1; fi
      sleep 30
    done ;;
  resume)
    test "$(date +%s)" -lt 1797981600 || { echo "夜间派发时限已到"; exit 1; }
    mkdir -p "$d/misty"
    exec tmux new-session -d -s jungle-j30-cycle -c "$PWD" \
      "bash scripts/j30_cycle/run.sh worker >> $d/run.log 2>&1" ;;
  worker)
    left=$((1797983700-$(date +%s)))
    test "$left" -gt 0
    exec timeout --kill-after=20s "${left}s" "$py" -B -u scripts/j30_cycle/run.py resume ;;
  stop) exec "$py" -B scripts/j30_cycle/run.py STOP ;;
  status) cat "$d/NEXT.md" ;;
  verify) exec "$py" -B scripts/j30_cycle/run.py verify ;;
  *) exit 2 ;;
esac
