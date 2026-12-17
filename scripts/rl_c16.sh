#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
c16_python=artifacts/envs/wsl-cuda-train/bin/python
c16_action=status
if test "$#" -gt 0; then c16_action=$1; fi
case "$c16_action" in
 run|start|resume)
   "$c16_python" -Bu -m jungle_nnue.c16_rollouts run
   if "$c16_python" -B - <<'PY'
import json
from pathlib import Path
p=Path('artifacts/runs/rl-c16/continuations-v1/status.json')
raise SystemExit(not p.exists() or json.loads(p.read_text())['state']!='completed')
PY
   then "$c16_python" -Bu -m jungle_nnue.c16_rollouts verify
        exec "$c16_python" -Bu -m jungle_nnue.c16_rollouts export
   fi;;
 status|pause|verify|export) exec "$c16_python" -Bu -m jungle_nnue.c16_rollouts "$c16_action";;
 *) exit 2;;
esac
