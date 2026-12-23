#!/usr/bin/env bash
# Explicit offline entry only. No production defaults are changed.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out="artifacts/runs/rl-j30-paths/${J30_RUN:-20261223-v1}"
py=artifacts/envs/wsl-cuda-train/bin/python
case "${1:-status}" in
  status)
    for phase in timing numeric replay check tests; do
      if test -s "$out/$phase.log"; then tail -2 "$out/$phase.log"; fi
    done ;;
  resume)
    mkdir -p "$out"
    exec 9>"$out/lock"
    flock -n 9
    for pair in benchmark:timing numerics:numeric replay:replay report:check; do
      phase=${pair%:*}
      log=${pair#*:}
      "$py" -B -u -m "jungle_nnue.j30.$phase" "$out" 2>&1 | tee -a "$out/$log.log"
    done
    "$py" -B -m unittest test_j30_paths test_native_accumulator test_native_tt_hash -v 2>&1 | tee "$out/tests.log" ;;
  check)
    "$py" -B -m jungle_nnue.j30.report "$out" ;;
  search)
    shift
    "$py" -B -m jungle_nnue.j30.search "$out" "$@" ;;
  *)
    echo "Expected status, resume, check or search" >&2
    exit 2 ;;
esac
