#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
engine_python=artifacts/envs/wsl-cuda-train/bin/python
engine_action=status
if test "$#" -gt 0; then engine_action=$1; fi
case "$engine_action" in
 run|start|resume)
   "$engine_python" -Bu -m jungle_nnue.c15_collect run
   if "$engine_python" -B - <<'PY'
import json
from pathlib import Path
p=Path('artifacts/runs/rl-c15/collect-v1/status.json')
raise SystemExit(not p.exists() or json.loads(p.read_text())['state']!='completed')
PY
   then "$engine_python" -Bu -m jungle_nnue.c15_collect verify
        exec "$engine_python" -Bu -m jungle_nnue.c15_collect export
   fi;;
 status|pause|verify|export) exec "$engine_python" -Bu -m jungle_nnue.c15_collect "$engine_action";;
 *) exit 2;;
esac
