"""C26 S5-only JSON type repair. Preserve frozen code and calculation results."""
import runpy
import sys
import shutil
import json
import subprocess
from pathlib import Path

runpy.run_path('scripts/c26.py')
from jungle_nnue.c23 import control as ctl
from jungle_nnue.c23.control import read,write,sha,require,OUT,ROOT
from jungle_nnue.c26 import review as rev
from jungle_nnue.c26.inputs import identity

D=rev.D


def recover(mode):
    require(ctl.s['stage']=='S5' and (OUT/'BLOCKED.zip').exists(),'S5 only')
    require(identity()==read(OUT/'manifest.json')['binding'],'changed inputs')
    require(sha(OUT/'freeze.json')==ctl.s['freeze_sha256'] and not (read(OUT/'missing.json') or {}).get('keys'),'incomplete')
    ctl.tick('复核 JSON 序列化与逐局结果',stage='S5')
    old=D/'jungle_nnue/c26/verify.py'
    require(sha(old)==sha(ROOT/'src/jungle_nnue/c26/verify.py'),'original')
    original=old.read_text()
    require(original.count("diag==read('cycles.json')")==1,'verifier')
    write(D/'verify.py',original.replace("diag==read('cycles.json')","json.loads(json.dumps(diag))==read('cycles.json')"))
    shutil.copy(Path(__file__),D)
    write(D/'repair.json',dict(stage='S5',before=sha(old),after=sha(D/'verify.py'),blocked=sha(OUT/'BLOCKED.zip'),
         message='首次复算时案例索引在内存中为元组，JSON 解码为列表。统一为 JSON 类型后逐值比较。保留冻结源码与本地故障包，计算未更改。'))
    scores=read(D/'scores.json')
    require(scores==json.loads(subprocess.check_output([sys.executable,'-B',D/'paired_score.py',D])),'scoring')
    write(D/'decision.json',dict(confirm=scores['eligible_for_confirmation'],gates=scores['gates'],deploy=False))
    write(D/'missing.json',[])
    write(OUT/'missing.json',[])
    def snapshot():
        write(D/'STATE.json',dict(ctl.s,status='COMPLETE',next_action='归档复核完成，停止',active_seconds=ctl.elapsed()))
        write(D/'NEXT.md','C26-v1 S5 COMPLETE\n复核完成，保留 H0。\n')
        rev.report(scores,read(D/'cycles.json'))
        f=D/'00-START.md'
        write(f,f.read_text()+'\n\nS5 首次核验遇到案例索引的元组与列表类型差异。统一 JSON 表示后重新核验，详见 repair.json。训练、棋谱和计分未修改。\n')
        rev.checksums()
    snapshot()
    first=rev.verify(D)
    write(D/'verification.json',first)
    ctl.tick('空目录复核',D/'verification.json')
    snapshot()
    tmp=rev.TARGET.with_suffix('.part')
    rev.compress(tmp)
    second=rev.check_zip(tmp)
    require(first==second,'clean replay')
    tmp.replace(rev.TARGET)
    write(OUT/'verified.json',second)
    write(OUT/'archive.json',dict(name=rev.TARGET.name,size=rev.TARGET.stat().st_size,sha256=sha(rev.TARGET)))
    shutil.copy(D/'00-START.md',OUT/'results.md')
    ctl.tick('独立复核通过，正式 H0 保持原状',OUT/'archive.json',status='COMPLETE')


if __name__=='__main__':
    ctl.main(recover)
