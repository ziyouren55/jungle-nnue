"""One exec per model and mode for Linux-only resident memory accounting."""
import json
import os
from pathlib import Path
import subprocess
import sys

from jungle_nnue.engine.rules import Position
from jungle_nnue.j30.benchmark import signature
from .base import OUT, REF, LABELS, dump, q16, read, require, sha
from .gate import cached
from .native import make
from .speed import PATHS
from .verify import oracle_data


def snapshot():
    rows=Path('/proc/self/status').read_text().splitlines()
    return {s.split(':')[0]:int(s.split()[1]) for s in rows if s.startswith(('VmRSS:', 'VmHWM:'))}


def sample(label,mode):
    p=read(OUT/'build.json')
    os.sched_setaffinity(0,{p['cpus'][0]})
    before=snapshot()
    e=make(label,mode,p)
    loaded=snapshot()
    d=e.search(Position.from_dict(REF['roots'][0]['pos']),max_nodes=21194).to_dict()
    end=snapshot()
    e.evaluator.close()
    if mode=='B':
        require(signature(d)==REF['roots'][0]['signatures'][label]['21194'],'RSS B')
    else:
        require(q16.semantic(d)==oracle_data(p,label,21194)['rows'][0]['semantic_sha256'],'RSS int')
    return dict(label=label,mode=mode,before_kib=before['VmRSS'],loaded_kib=loaded['VmRSS'],
                after_first_kib=end['VmRSS'],peak_kib=end['VmHWM'],growth_kib=end['VmRSS']-before['VmRSS'])


def memory(run=False):
    key=sha(dump([sha(Path(__file__).read_bytes()),read(OUT/'selection.json')]))
    def measure():
        return [json.loads(subprocess.check_output([sys.executable,'-B','-m','jungle_nnue.j30_int.memory',l,m]))
                for l in LABELS for m in PATHS]
    return cached(OUT/'memory.json',key,measure if run else None)


if __name__=='__main__':
    if len(sys.argv)==3:
        print(json.dumps(sample(*sys.argv[1:])))
    else:
        print(memory(True))

