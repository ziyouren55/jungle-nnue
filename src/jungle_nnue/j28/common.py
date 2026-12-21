"""Durable inputs, isolated references and predeclared openings."""
import gzip
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from ..c23 import control as ctl,jobs,data
from ..c23.control import CFG,OUT,ROOT,KIT,read,write,require,sha
from ..c23.logic import family,initial_position,Move,fingerprint
from ..engine.rules import _play_legal
from ..c24.pipeline import old_keys,OLD,preflight
from ..c25.pipeline import parents,ARCHIVE,PREV

SOURCE=ROOT/'docs/external-reviews/attachments/2026-12-21-c27-c30'
C25=ROOT/'artifacts/runs/rl-c25/20261221-v1'
C26=ROOT/'artifacts/runs/rl-c26/20261221-v1'
SEEDS=CFG['seeds']
D=OUT/'review'
STAGES=('external','main','standard')


def lock(p,x):
    x=json.loads(json.dumps(x,allow_nan=False))
    if not p.exists():
        write(p,x)
    require(read(p)==x,'changed '+str(p))
    return x


def saved(p,x):
    write(p,jobs.compress(x))
    return sha(p)


def load(p,h):
    require(sha(p)==h,str(p))
    return jobs.get(p)


def mark(name,seconds):
    p=OUT/(name+'-start.json')
    if not p.exists():
        write(p,dict(start=ctl.elapsed(),limit=seconds))
    return read(p)['start']+seconds


def check(limit):
    ctl.check()
    if ctl.elapsed()>=limit:
        raise TimeoutError('module time limit')


def spec():
    s=jobs.native_spec()
    for k,r in CFG['sources'].items():
        s['models']['G1-'+k]=r['G1']
    return s


def identity():
    import numpy,torch
    from ..c23 import fit
    from ..c25.pipeline import restore_parent
    require(fit.OUT==OUT==jobs.OUT and OUT.parent.name=='rl-j28' and fit.DEVICE=='cuda','isolation')
    require(sha(C26/'freeze.json')==CFG['C26_freeze_sha256'] and
            sha(C26/CFG['C26_original']['name'])==CFG['C26_original']['sha256'],'C26 archive')
    require(sha(C25/'dev.gz')==CFG['dev'],'dev')
    require(sha(OLD/'C23-review-compact-20261220.zip')=='2487e02b771b562c2d8065cf1ee6c06b8b2844248a23438c592bc441b5688642','C23')
    require(sha(C25/'C25-review-compact-20261221.zip')=='da80418d9f1e0dc8a73502040a9bfc736666a953d0ee250d5ac6c82ff1a65a96','C25')
    for row in (SOURCE/'SHA256SUMS').read_text().splitlines():
        h,f=row.split()
        require(sha(SOURCE/f)==h,f)
    for v in (CFG['misty'],CFG['library']):
        require(sha(ROOT/v['path'])==v['sha256'],'binary')
    refs=parents()
    base=fit.baseline()
    for k,r in CFG['sources'].items():
        restore_parent(base,int(k))
        require(refs['G1-'+k]==r['G1'] and fit.weight_hash(base)==r['initial'] and
                read(C26/'fit'/('B-'+k)/'result.json')['weights']==r['B1_weights'],'parent')
    files=[ROOT/'scripts/j28.py',ROOT/'scripts/j28.sh',KIT/'RUN.md',KIT/'STATE.template.json']
    files+=sorted((ROOT/'src/jungle_nnue').rglob('*.py'))+sorted(SOURCE.glob('*.*'))
    return dict(code={str(p.relative_to(ROOT)):sha(p) for p in files},clock=read(OUT/'clock.json'),
                torch=str(torch.__version__),numpy=numpy.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),python=sys.version,inputs=spec(),protocol=ctl.PROTOCOL)


def setup():
    p=OUT/'manifest.json'
    key=identity()
    if not p.exists():
        require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty tree')
        write(p,dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),binding=key))
    require(read(p)['binding']==key,'binding')
    for k in ['history.gz','history.json']:
        if not (OUT/k).exists():
            write(OUT/k,(OLD/k).read_bytes())
        require(sha(OUT/k)==sha(OLD/k),k)
    if not (OUT/'preflight.json').exists():
        write(OUT/'preflight.json',preflight())
    write(OUT/'protocol.json',(SOURCE/'protocol.json').read_bytes())


def earlier():
    h=old_keys()
    for p,key in [(ARCHIVE,'prior24'),(C25/'C25-review-compact-20261221.zip','prior25')]:
        h.update(old_keys(p,key,('collection',*STAGES)))
    cache=OUT/'prior26.gz'
    stamp=OUT/'prior26.json'
    if not stamp.exists():
        keys=set()
        def add(moves):
            p=initial_position()
            for i,m in enumerate(moves,1):
                p=_play_legal(p,Move(*m))
                if i>=9:
                    keys.add(bytes.fromhex(family(p)))
        with zipfile.ZipFile(C26/CFG['C26_original']['name']) as z:
            for arr in json.loads(z.read('openings.json')).values():
                for row in arr:
                    add(row['moves'])
            for t in STAGES:
                for line in z.open(t+'.jsonl'):
                    s=json.loads(line)['moves']
                    add(zip([ord(a)-33 for a in s[::2]],[ord(a)-33 for a in s[1::2]]))
        write(cache,gzip.compress(b''.join(sorted(keys)),mtime=0,compresslevel=1))
        write(stamp,dict(count=len(keys),sha256=sha(cache)))
    require(sha(cache)==read(stamp)['sha256'],'C26 keys')
    raw=gzip.decompress(cache.read_bytes())
    h.update(raw[i:i+32].hex() for i in range(0,len(raw),32))
    return h


def openings():
    p=OUT/'queues.gz'
    if not p.exists():
        groups=[('external',1,256),('internal',2,128),('timing',3,64),
                ('optional27internal',4,128),('optional27external',5,128),('train',0,6144)]
        saved(p,data.queues(140000000,groups,earlier()))
    return jobs.get(p)['queues']
