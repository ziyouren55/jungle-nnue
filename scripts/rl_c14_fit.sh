#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
base=artifacts/runs/rl-c14
fit=$base/fit-v1
ev=$base/eval-v1
alt=$base/explore-v1
case "${1:-status}" in
 start|resume)
   mkdir -p "$fit" "$ev" "$alt"
   if test -f "$ev/summary.json"; then echo 已复核; exit 0; fi
   if tmux has-session -t =nnue-c14-fit 2>/dev/null; then echo 已运行; exit 0; fi
   if test -f "$base/PAUSE"; then mv "$base/PAUSE" "$base/PAUSE.previous"; fi
   tmux new-session -d -s nnue-c14-fit -c "$PWD" "bash scripts/rl_c14_fit.sh run >> $base/fit.log 2>&1";;
 run)
   fit_job() {
      if ! grep -qs '"state": "completed"' "$fit/status.json"; then
         taskset -c 22 "$py" -Bu -m jungle_nnue.c14_fit
      fi
   }
   fit_job &
   pid=$!
   if ! grep -qs '"state": "completed"' "$alt/status.json"; then
      "$py" -Bu -m jungle_nnue.c14_explore run
   fi
   wait "$pid"
   if ! grep -qs '"state": "completed"' "$alt/status.json"; then exit 0; fi
   if ! test -f "$alt/summary.json"; then
      "$py" -Bu -m jungle_nnue.c14_explore verify
   fi
   if ! grep -qs '"state": "completed"' "$fit/status.json" || test -f "$fit/STOP"; then exit 0; fi
   if test -f "$base/PAUSE"; then exit 0; fi
   if ! grep -qs '"state": "completed"' "$ev/status.json"; then
      "$py" -Bu -m jungle_nnue.c14_eval run
   fi
   if grep -qs '"state": "completed"' "$ev/status.json"; then
      exec "$py" -Bu -m jungle_nnue.c14_eval verify
   fi;;
 pause)
   for d in "$alt" "$fit" "$ev"; do
      if grep -qs '"state": "running"' "$d/status.json"; then touch "$d/STOP"; fi
   done
   touch "$base/PAUSE";;
 status)
   for d in "$alt" "$fit" "$ev"; do if test -f "$d/status.json"; then cat "$d/status.json"; fi; done
   if test -f "$ev/summary.json"; then echo 已复核; fi;;
 verify|smoke) exec "$py" -Bu -m jungle_nnue.c14_eval "$1";;
 *) exit 2;;
esac
