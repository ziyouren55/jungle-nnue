"""C26 source checks, sample reconstruction, timing and isolated openings."""
import gzip
import json
import math
import platform
import subprocess
import sys
import zipfile
from collections import defaultdict
from statistics import mean
from ..c23 import control as ctl, jobs, data
from ..c23.control import ROOT,OUT,CFG,KIT,read,write,require,sha
from ..c23.logic import fingerprint,order,pool,replay,probability,position_hash
from ..c24.pipeline import old_keys,OLD
from ..c25.pipeline import parents,PREV,ARCHIVE,restore_parent

SOURCE=ROOT/'docs/external-reviews/attachments/2026-12-21-c26'
LAST=ROOT/'artifacts/runs/rl-c25/20261221-v1'
ZIP=LAST/CFG['archives']['C25']['name']
TIERS=('external','main','standard')


def immutable(p,x):
    if not p.exists():
        write(p,x)
    require(read(p)==x,'changed '+p.name)


def identity():
    import torch,numpy
    from ..c23 import fit
    require(OUT==jobs.OUT==fit.OUT and OUT.parent.name=='rl-c26','isolation')
    require(fit.DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled(),'cuda')
    for row in (SOURCE/'SHA256SUMS').read_text().splitlines():
        h,f=row.split()
        require(sha(SOURCE/f)==h,f)
    refs=CFG['references']
    for v in [CFG['library'],CFG['misty']]+[v for ref in refs.values() for v in ref.values()]:
        require(sha(ROOT/v['path'])==v['sha256'],v['path'])
    require(sha(ZIP)==CFG['archives']['C25']['sha256'] and sha(LAST/'freeze.json')==CFG['freeze25'],'C25')
    require(read(LAST/'roster.json')['library']==CFG['library'] and
            all(read(LAST/'roster.json')['models'][k]==v for k,v in refs.items()),'roster')
    require(sha(OLD/'C23-review-compact-20261220.zip')==CFG['prior'],'C23')
    require(all(refs[k]==v for k,v in parents().items()),'C24 parents')
    base=fit.baseline()
    for s,src in CFG['sources'].items():
        restore_parent(base,int(s))
        require(fit.weight_hash(base)==src['initial']==read(LAST/'review/parents.json')[s],'parent')
    for name in ['self-2521','self-2522','dev']:
        p=LAST/(name+'.gz')
        expected=CFG['dev'] if name=='dev' else CFG['sources'][name[-4:]]['index']
        require(sha(p)==expected==read(LAST/'indices.json')[name],name)
        if not (OUT/p.name).exists():
            write(OUT/p.name,p.read_bytes())
        require(sha(OUT/p.name)==expected,name)
    paths=[ROOT/'scripts/c26.py',ROOT/'scripts/c26.sh',KIT/'RUN.md',KIT/'STATE.template.json']
    paths+=sorted((ROOT/'src/jungle_nnue').rglob('*.py'))+sorted(SOURCE.glob('*.*'))
    return dict(first_start=ctl.START,deadline=CFG['deadline'],dispatch_until=ctl.START+41400,
                code={str(p.relative_to(ROOT)):sha(p) for p in paths},python=sys.version,
                cuda=torch.version.cuda,torch=str(torch.__version__),numpy=numpy.__version__,
                gpu=torch.cuda.get_device_name(),platform=platform.platform(),cpus=jobs.cores(),
                protocol=ctl.PROTOCOL,inputs=read(LAST/'indices.json'),references=refs)


def audit():
    result=json.loads(subprocess.check_output([sys.executable,'-B',SOURCE/'audit_rows.py',LAST]))
    require(sha(LAST/'ledger.gz')==read(LAST/'indices.json')['ledger'],'ledger')
    ledger=jobs.get(LAST/'ledger.gz')
    for name in ['self-2521','self-2522','dev']:
        ctl.check()
        rows=jobs.get(OUT/(name+'.gz'))
        grouped=defaultdict(list)
        for r in rows:
            grouped[r['family']].append(r)
        seed=0 if name=='dev' else int(name[-4:])
        count=0
        raw={}
        for item in ledger:
            if not item['accepted'] or item['source']!=name:
                continue
            p=LAST/'raw'/item['split']/(item['key']+'.json.gz')
            require(sha(p)==item['sha'],'raw source')
            x=jobs.get(p)
            key=x['family']
            require(x['seed']==seed and key==item['family'] and x['freeze']==CFG['freeze25'] and
                    x['pair']==('G1-G1' if seed else 'H0-H0') and x['nodes']==8192 and not x['reject'],'producer')
            g=replay(x,True)
            eligible={r['ply']:r for r in pool(x)[0]}
            seq=grouped.pop(key)
            require([r['slot'] for r in seq]==list(range(16)),'slots')
            raw[key]=item['sha']
            for r in seq:
                i=r['ply']
                pos=g.positions[i]
                t=x['turns'][i-16]
                require(r==dict(eligible[i],slot=r['slot'],state=pos.to_dict()) and
                    position_hash(pos)==r['id'] and t['side']==pos.side==r['side'] and
                    t['kind'] in ('exact','proven_win','proven_loss','proven_draw') and
                    abs(probability(t['v'],t['kind'])-r['q'])<=1e-12 and
                    (1+pos.side*x['end']['winner'])/2==r['z'],'label '+key)
                count+=1
        require(not grouped and count==(16384 if seed else 2048),'coverage')
        result.setdefault(str(seed),{}).update(verified=count,raw_digest=fingerprint(raw))
        if seed:
            doc=CFG['sources'][str(seed)]
            require(fingerprint(order(count,seed))==doc['shuffle'],'shuffle')
            require(sha(LAST/'review'/(name+'.jsonl'))==doc['review_jsonl'],'compact')
    return result


def timing(t,means,cores):
    w=min(8,cores)
    v=min(10,cores)
    estimates={str(n):t+1800+1.3*(14*n*means['external']/w+512*(means['main']+means['standard'])/v)
               for n in CFG['external_profiles']} if means else {}
    n=next((int(n) for n,x in estimates.items() if x<=41400),0) if estimates else 128
    return dict(seconds=means,elapsed=t,wE=w,wI=v,estimates=estimates,N=n)


def openings():
    for k in ('history.gz','history.json'):
        if not (OUT/k).exists():
            write(OUT/k,(OLD/k).read_bytes())
        require(sha(OUT/k)==sha(OLD/k),k)
    history=old_keys()
    for path,key in [(ARCHIVE,'prior24'),(ZIP,'prior25')]:
        history.update(old_keys(path,key,('collection',*TIERS)))
    tp=OUT/'timing.json'
    if not tp.exists():
        means={}
        for tier,n in zip(TIERS,[1152,6144,1536]):
            times=[jobs.get(p)['seconds'] for p in sorted((LAST/'raw'/tier).glob('*.gz'))]
            require(all(math.isfinite(v) and v>0 for v in times),'time')
            if len(times)!=n:
                means={}
                break
            means[tier]=mean(times)
        write(tp,timing(ctl.elapsed(),means,len(jobs.cores())))
    n=read(tp)['N']
    q=OUT/'queues.gz'
    if not q.exists():
        segments=([('external',0,n)] if n else [])+[('internal',1,128)]
        book=data.queues(CFG['external_seed_start'],segments,history)
        write(q,jobs.compress(book))
    book=jobs.get(q)['queues']
    schedule=dict(N=n,external=[r['seed'] for r in book.get('external',[])],internal=[r['seed'] for r in book['internal']])
    immutable(OUT/'schedule.json',schedule)
    return n,dict(external=book.get('external',[]),main=book['internal'],standard=book['internal'])
