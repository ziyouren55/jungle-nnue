#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
dir=artifacts/runs/rl-c19
mkdir -p "$dir"
case "${1:-status}" in
 start|resume)
   if test -s "$dir/summary.json"; then cat "$dir/summary.json"; exit; fi
   tmux new-session -d -s nnue-c19 -c "$PWD" "bash scripts/rl_c19.sh run >> $dir/run.log 2>&1";;
 pause)
   touch "$dir/PAUSE"
   if test -s "$dir/current"; then touch "$(cat "$dir/current")/STOP"; fi;;
 status)
   if test -s "$dir/summary.json"; then cat "$dir/summary.json"
   elif test -s "$dir/current"; then cat "$dir/current"; cat "$(cat "$dir/current")/status.json" || true
   fi
   tail -4 "$dir/run.log" || true;;
 run)
   exec 9>"$dir/pipeline.lock"
   flock -n 9
   rm -f "$dir/PAUSE"
   run_stage() {
      local path="$dir/$1"
      shift
      mkdir -p "$path"
      echo "$path" > "$dir/current"
      if test -f "$dir/PAUSE"; then exit 0; fi
      if grep -qs '"state": "completed"' "$path/status.json"; then return; fi
      echo "C19 $path $(date -Is)"
      "$py" -Bu -m jungle_nnue.c19 "$@"
      if ! grep -qs '"state": "completed"' "$path/status.json"; then exit 0; fi
   }
   run_stage probe collect probe
   run_stage probe-training/smoke train probe
   run_stage probe-training/internal match probe
   run_stage collect collect 1745
   for seed in 1745 1746; do
      run_stage "$seed/fit" train "$seed"
      run_stage "$seed/internal" match "$seed"
   done
   "$py" -Bu -m jungle_nnue.c19 summary;;
 *) exit 2;;
esac
