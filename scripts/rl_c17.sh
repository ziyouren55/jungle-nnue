#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
c17_python=artifacts/envs/wsl-cuda-train/bin/python
c17_action=status
if test "$#" -gt 0; then c17_action=$1; fi
case "$c17_action" in
 run|start|resume)
   "$c17_python" -Bu -m jungle_nnue.c17_coverage run
   if "$c17_python" -B - <<'PY'
import json
from pathlib import Path
p=Path('artifacts/runs/rl-c17/coverage-v1/status.json')
raise SystemExit(not p.exists() or json.loads(p.read_text())['state']!='completed')
PY
   then "$c17_python" -Bu -m jungle_nnue.c17_coverage verify
        exec "$c17_python" -Bu -m jungle_nnue.c17_coverage export
   fi;;
 status|pause|verify|export) exec "$c17_python" -Bu -m jungle_nnue.c17_coverage "$c17_action";;
 *) exit 2;;
esac
