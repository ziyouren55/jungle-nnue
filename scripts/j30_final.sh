#!/usr/bin/env bash
set -euo pipefail
cd "${J30_FINAL_ROOT:-$(dirname "$0")/..}"
ROOT=$PWD
X="$ROOT/artifacts/runs/rl-j30-final/20261223-v1"
PY="$ROOT/artifacts/envs/wsl-cuda-train/bin/python"
export J30_FINAL_OUT="$X" J30_INT_RUN=paths-v1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$X/frozen/src"
case "${1:-status}" in
 status)
   if [[ -f "$X/STATE.json" ]]; then cat "$X/STATE.json"; echo; fi
   if [[ -f "$X/review.json" ]]; then cat "$X/review.json"; echo; fi
   if [[ -e "$X/STOP" ]]; then echo "已请求暂停"; fi
   if [[ -f "$X/worker.lock" ]] && ! flock -n "$X/worker.lock" true; then echo '运行中'; fi ;;
 check)
   "$PY" -B - "$X" <<'PY'
from pathlib import Path
import hashlib,json,subprocess,sys,tempfile,zipfile
root=Path(sys.argv[1])
info=json.loads((root/'review.json').read_bytes())
file=root/info['file']
if hashlib.sha256(file.read_bytes()).hexdigest()!=info['sha256']:
    raise ValueError('archive digest')
with tempfile.TemporaryDirectory(dir=root) as tmp:
    with zipfile.ZipFile(file) as z:
        z.extractall(tmp)
    got=subprocess.check_output([sys.executable,'-B','audit.py'],cwd=tmp)
    if json.loads(got)!=info['recheck']:
        raise ValueError('review figures')
    print('OK',file.name,info['sha256'])
PY
   ;;
 pause)
   touch "$X/STOP"; echo '当前块结束后暂停' ;;
 resume)
   test -d "$X/frozen/.git"
   if tmux -L j30-final has-session -t qualification 2>/dev/null; then echo '已有后台任务'; exit 1; fi
   if [[ -e "$X/STOP" ]]; then mv "$X/STOP" "$X/pause-$(date +%s)"; fi
   launcher="$(mktemp "$X/launcher-XXXXXXXX.sh")"
   cp scripts/j30_final.sh "$launcher"
   tmux -L j30-final new-session -d -s qualification -c "$ROOT" "J30_FINAL_ROOT='$ROOT' bash '$launcher' worker >> '$X/run.log' 2>&1"
   echo "后台日志 $X/run.log" ;;
 worker)
   exec 9>"$X/worker.lock"
   flock -n 9 || exit 1
   cd "$X/frozen"
   if [[ ! -f "$X/played.json" ]]; then "$PY" -B -u -m jungle_nnue.j30_final.run; fi
   cd "$ROOT"
   if [[ -e "$ROOT/src/jungle_nnue/j30_final/report.py" ]]; then
       "$PY" -B -u "$ROOT/src/jungle_nnue/j30_final/report.py"
   fi ;;
 report)
   exec 9>"$X/worker.lock"; flock -n 9 || exit 1
   "$PY" -B -u "$ROOT/src/jungle_nnue/j30_final/report.py" ;;
 *) echo 'scripts/j30_final.sh status|pause|resume|report|check'; exit 2 ;;
esac
