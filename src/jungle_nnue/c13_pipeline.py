"""Frozen C13 workflow. Phase inputs and completed game records survive restart."""
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait
from .c13_control import ROOT, CONFIG, CFG, BASE, TEST
from .c11_prepare import (BASE as C11, OLD, PREV, C6, PARENT, read, bound, _write,
                          _binding, rows, native_binding, tactics, digest)
from .c11_matches import table, check_record
from .c11_stats import analyze
from .c3_rollouts import (make_openings, evaluators, audit_record, play_record,
                          _family, Position, rules_families, replay, write_rows)
from .c3_expansion import evaluation_inventory
from .c3_training import read_jsonl

STOP=BASE/'STOP'
SOURCE=ROOT/CFG.get('source',CFG['output'])
M='Misty-T100' if 'mix' in CFG else 'Misty-D4'
NAMES=('H0','M1','M2-RL','M2-Control')
SEED=CFG['statistics']
DEADLINE=float(os.environ.get('C13_DEADLINE','inf'))
C12=ROOT/'artifacts/runs/rl-c12/20261214-v1'
P=BASE/'protocol'
D=BASE/'data'
EV=BASE/'evaluation'
T=BASE/'training'
def guard():
    if time.time()>=DEADLINE:
        STOP.touch()
    if STOP.exists():
        raise SystemExit(0)


def progress(**kw):
    _write(BASE/'progress.json',dict(stage=sys.argv[1],**kw))


def immutable(path,obj):
    if path.exists():
        if read(path)!=json.loads(json.dumps(obj)):
            raise ValueError('identity mismatch '+str(path))
    else:
        _write(path,obj)



def roster():
    path=C12/'P4.done.json'
    assert bound(ROOT,path)['sha256']==CFG['roster']
    refs=read(path)['roster']
    result={name:refs[name] for name in NAMES}
    for ref in result.values():
        _binding(ROOT,ref)
    return result


def phase_schedule(stage):
    pairs=[]
    for name in NAMES[:4 if stage=='A' else 2]:
        new,old=name+'-N',name+'-O'
        pairs.extend([(new,name),(old,name),(new,old)])
        pairs.extend((key,M) for key in (name,new,old))
    pairs.append(('M1-N','H0-N'))
    if stage=='B':
        pairs.extend([('M1-O','H0-O'),('M1','H0')])
    assert len(set(pairs))==len(pairs)==(25 if stage=='A' else 15)
    return pairs


def run(stage):
    if not __debug__:
        raise RuntimeError('assertions required')
    for folder in (P,D,EV,T):
        folder.mkdir(parents=True,exist_ok=True)
    if 'mix' in CFG:
        for key,sha in CFG['inputs'].items():
            assert bound(ROOT,SOURCE/(key+'.done.json'))['sha256']==sha
    players=roster()
    if TEST or stage in ('fitA','fitB','fitC','trial'):
        from .c13_fit import execute
    elif stage in ('sources','split'):
        from .c13_data import execute
    else:
        from .c13_games import execute
    result=execute(stage,players)
    guard()
    _write(BASE/(stage+'.done.json'),result)
    print('verified',stage,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
