"""One-shot, resumable G1 qualification. All actions are local and non-promoting."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import datetime
import os
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from jungle_nnue.c23.logic import slots, replay, family
from jungle_nnue.c25.collect import admit
from jungle_nnue.j30.benchmark import cores
from jungle_nnue.j30_int.base import ROOT, KIT, read, sha, dump, atomic, seal, require
from jungle_nnue.j30_stack.speed import timing
from .prepare import OUT, historical, SEGMENTS
from .games import setup, worker, SEEDS, CAP, MODES

STOP=OUT/'STOP'
CTX=mp.get_context('spawn')
SEQ=('B-1','LOCAL-1','LOCAL-2','B-2')
WIDTHS=(12,8,6,4,2,1)
BATCH=dict(smoke=24,holdout=24,replay=24,pilot=64,fixed=48,clock=48,calibration=32)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def status(stage,done=0,total=0,**extra):
    s=dict(stage=stage,done=done,total=total,updated=now(),**extra)
    atomic(OUT/'STATE.json',dump(s))
    atomic(OUT/'NEXT.md',(f"# J30 联合验证\n\n更新日期 {now()[:10]}\n\n{stage} {done}/{total}\n\n"
          "在原仓库根目录运行 scripts/j30_final.sh status 或 scripts/j30_final.sh resume。\n").encode())
    print(now(),stage,done,total,extra,flush=True)


def event(stage,**data):
    with (OUT/'events.jsonl').open('ab') as f:
        f.write(dump(dict(when=now(),stage=stage,**data))+b'\n')
        f.flush()
        os.fsync(f.fileno())


def freeze():
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'uncommitted snapshot')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    libs,_,_=timing()
    p=read(KIT/'protocol.json')
    require(p['train'] is False and p['production_write'] is False and
            p['search']['production_nodes']==CAP and tuple(p['models'])==('G1-2521','G1-2522'),'protocol')
    cpus=cores()[:12]
    require(len(cpus)==12,'physical cores')
    binding=dict(protocol=p,libs=libs,revision=revision,cpus=cpus,segments={k:list(v) for k,v in SEGMENTS.items()},
                 candidate='LOCAL',baseline='B',order=list(SEQ),widths=list(WIDTHS),batch=BATCH,
                 calibration='16 families x 2 seeds x 2 modes x 3, elapsed P95 <= 110 ms each',
                 holdout='B alternating trajectory. 18,60,120. fourfold on move,PV,depth,nodes,proof,threshold.',
                 pilot='C28 paired admission by prefix order, first 16 ranked, isolated each round',
                 book=sha((OUT/'book.json.gz').read_bytes()),history=read(OUT/'protection.json'),
                 rules=sha((ROOT/'docs/external-reviews/attachments/2026-12-23-j30-int/02-EXPERIMENTS.md').read_bytes()),
                 code={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))},
                 numpy=np.__version__,python=sys.version)
    binding['run_id']=sha(dump(binding))
    seal(OUT/'plan.json',binding)
    return binding


class History:
    def __init__(self,seen):
        self.seen=seen
    def __contains__(self,k):
        return bytes.fromhex(k) in self.seen


def tasks(book,stage,mode='',rep=0):
    seq=[]
    if stage=='replay':
        return [dict(stage=stage,seed=r['line'],nodes=CAP,**r) for r in book['replay']]
    for j,r in enumerate(book['queues'][stage]):
        for seed in ((SEEDS[j%2],) if stage=='holdout' else SEEDS):
            for side in ((1,-1) if stage in ('clock','fixed') else (1,)):
                seq.append(dict(stage=stage,family=r['family'],seed=seed,prefix=r['prefix'],side=side,
                                nodes=CAP if stage not in ('calibration','clock') else None,
                                clock_ms=100 if stage in ('calibration','clock') else None,
                                order=list(MODES[::1 if (j+SEEDS.index(seed))%2==0 else -1]),
                                mode=mode,rep=rep))
    return seq


def key(plan,job,width):
    return sha(dump([plan['run_id'],job,width]))


@contextmanager
def pool(plan,width,modes):
    lanes=CTX.Queue()
    for cpu in plan['cpus'][:width]:
        lanes.put(cpu)
    barrier=CTX.Barrier(width+1)
    with ProcessPoolExecutor(width,mp_context=CTX,initializer=setup,
                             initargs=(plan,plan['cpus'][:width],modes,lanes,barrier)) as p:
        warm=[p.submit(os.getpid) for _ in range(width)]
        barrier.wait(240)
        for f in warm:
            f.result()
        yield p


def verify_file(f,record,job,plan):
    require(sha(f.read_bytes())==record['sha'] and f.name==record['file'],'raw SHA '+str(f))
    g=read(f)
    require(g['run_id']==plan['run_id'] and all(g[k]==v for k,v in job.items()),'job key')
    return g


def extraction(pairs,protected,seen,hist):
    ledger=[]
    for a,b in zip(pairs[::2],pairs[1::2],strict=True):
        require(a['family']==b['family'] and (a['seed'],b['seed'])==SEEDS,'family order')
        hits=set()
        reasons,kept=admit([a,b],protected,set(),seen,hist,hits)
        ok=set(reasons)=={'accepted'}
        lines=[]
        for x,rows,why in zip((a,b),kept,reasons):
            chosen=slots(rows,'train')[0] if ok else []
            lines.append(dict(seed=x['seed'],reason=why,eligible=len(rows),rows=chosen,
                              reject=x['reject'],end=x['end'],plies=len(x['moves'])))
        ledger.append(dict(family=a['family'],accepted=ok,lines=lines,history_hits=len(hits)))
    return ledger


def stage_run(plan,book,stage,tag,width,mode='',rep=0,history=None):
    seq=tasks(book,stage,mode,rep)
    root=OUT/'stages'/tag
    ids=[key(plan,j,width) for j in seq]
    require(len(ids)==len(set(ids)),tag)
    spec=dict(run_id=plan['run_id'],tag=tag,width=width,stage=stage,keys=ids)
    seal(root/'queue.json',spec)
    size=BATCH[stage]
    timed=stage in ('pilot','calibration')
    batches=[]
    seen=set()
    protected={k for group in book['queues'].values() for r in group for k in r['keys']}
    modes=(*MODES,'SIM') if stage=='holdout' else MODES
    event(tag,state='enter',width=width)
    start=time.monotonic()
    session=None
    done=0
    try:
        for offset in range(0,len(seq),size):
            jobs=seq[offset:offset+size]
            ks=ids[offset:offset+size]
            stamp=root/f'block-{offset:04}.json.gz'
            batchkey=sha(dump([tag,ks]))
            if stamp.exists():
                row=read(stamp)
                require(row['key']==batchkey and len(row['records'])==len(jobs),'block key')
                raw=[verify_file(root/row['attempt']/rec['file'],rec,j,plan)
                     for rec,j in zip(row['records'],jobs)]
                if stage=='pilot':
                    require(extraction(raw,protected,seen,history)==row['ledger'],'restored admission order')
            else:
                if STOP.exists():
                    raise InterruptedError(tag+' paused before '+str(offset))
                require(shutil.disk_usage(OUT).free>5*2**30,'less than 5 GiB available')
                if session is None:
                    session=pool(plan,width,modes)
                    workers=session.__enter__()
                attempt=f'batch-{offset:04}-{time.time_ns()}' if timed else 'raw'
                out=root/attempt
                out.mkdir(parents=True,exist_ok=True)
                t0=time.perf_counter()
                pending={}
                records={}
                for j,k in zip(jobs,ks):
                    f=out/(k+'.json.gz')
                    rc=f.with_suffix('.receipt')
                    if rc.exists():
                        rec=read(rc)
                        verify_file(f,rec,j,plan)
                        records[k]=rec
                    else:
                        if f.exists():
                            # A crash after rename and before receipt may leave one complete game.
                            obj=read(f)
                            require(all(obj[x]==y for x,y in j.items()) and obj['run_id']==plan['run_id'],'partial task')
                            if stage in ('fixed','clock'):
                                replay(obj)
                            rec=dict(file=f.name,sha=sha(f.read_bytes()),bytes=f.stat().st_size,
                                     seconds=obj['elapsed'],decisions=len(obj['turns']))
                            seal(rc,rec)
                            records[k]=rec
                        else:
                            pending[workers.submit(worker,(j,str(f)))]=(k,rc)
                for future in as_completed(pending):
                    k,rc=pending[future]
                    rec=future.result()
                    seal(rc,rec)
                    records[k]=rec
                    if len(records)%12==0:
                        status(tag,offset+len(records),len(seq),verified_blocks=len(batches),width=width)
                ordered=[records[k] for k in ks]
                raw=[verify_file(out/r['file'],r,j,plan) for r,j in zip(ordered,jobs)]
                ledger=extraction(raw,protected,seen,history) if stage=='pilot' else []
                if stage=='pilot':
                    seal(out/'admission.json.gz',ledger)
                    require(read(out/'admission.json.gz')==ledger,'admission readback')
                row=dict(key=batchkey,attempt=attempt,records=ordered,ledger=ledger,seconds=time.perf_counter()-t0)
                seal(stamp,row)
            done+=len(jobs)
            batches.append(dict(file=stamp.name,sha=sha(stamp.read_bytes()),seconds=row['seconds']))
            status(tag,done,len(seq),verified_blocks=len(batches),width=width,
                   wall=round(sum(b['seconds'] for b in batches),2))
    finally:
        if session is not None:
            session.__exit__(None,None,None)
    result=dict(**spec,blocks=batches,wall=sum(x['seconds'] for x in batches))
    seal(root/'complete.json',result)
    event(tag,state='verified',seconds=time.monotonic()-start)
    return result


def records(tag):
    root=OUT/'stages'/tag
    doc=read(root/'complete.json')
    for b in doc['blocks']:
        stamp=root/b['file']
        require(sha(stamp.read_bytes())==b['sha'],'stamp')
        row=read(stamp)
        for rec in row['records']:
            f=root/row['attempt']/rec['file']
            require(sha(f.read_bytes())==rec['sha'],'record')
            yield read(f)


def run():
    status('preflight')
    plan=freeze()
    book=read(OUT/'book.json.gz')
    require(sha((OUT/'additional.bin').read_bytes())==plan['history']['extra'],'history')
    smoke=stage_run(plan,book,'smoke','smoke',12)
    vals=list(records('smoke'))
    require(all(x['turns'][0]['nodes']==CAP or x['turns'][0]['kind'].startswith('proven') for x in vals),'smoke')
    estimate=dict(roots=144,elapsed=smoke['wall'],nodes=sum(t['nodes'] for g in vals for t in g['turns']),
                  free_bytes=shutil.disk_usage(OUT).free)
    if not (OUT/'preflight.json').exists():
        seal(OUT/'preflight.json',estimate)
    stage_run(plan,book,'holdout','holdout',12)
    stage_run(plan,book,'replay','replay',12)
    hist=History(historical())
    require(len(hist.seen)==book['historical'],'history count')
    for tag in SEQ:
        mode,rep=tag.split('-')
        stage_run(plan,book,'pilot',tag,12,mode,int(rep),hist)
        if rep=='2':
            def decisions(x):
                return [{k:v for k,v in t.items() if k not in ('seconds','wall')} for t in x['turns']]
            for a,b in zip(records(mode+'-1'),records(tag),strict=True):
                require(all(a[k]==b[k] for k in ('moves','end','reject','family','seed')) and
                        decisions(a)==decisions(b),
                        ('pilot repeat drift',tag,a['family']))
    del hist
    stage_run(plan,book,'fixed','fixed',12)
    calibration=[]
    for width in WIDTHS:
        tag='calibration-'+str(width)
        stage_run(plan,book,'calibration',tag,width)
        turns=[t for x in records(tag) for t in x['turns']]
        p95={mode:float(np.percentile([1000*t['wall'] for t in turns if t['actor']==mode],95)) for mode in MODES}
        calibration.append(dict(width=width,p95_ms=p95))
        if max(p95.values())<=110:
            break
    seal(OUT/'calibration.json',dict(trials=calibration,width=width,valid=max(p95.values())<=110))
    stage_run(plan,book,'clock','clock',width)
    status('games_complete',5120,5120)
    seal(OUT/'played.json',dict(run_id=plan['run_id'],stages={
        f.parent.name:sha(f.read_bytes()) for f in sorted((OUT/'stages').glob('*/complete.json'))}))


if __name__=='__main__':
    try:
        run()
    except InterruptedError as e:
        status('paused',reason=str(e))
        sys.exit(75)
    except BaseException:
        status('blocked',error=traceback.format_exc()[-2500:])
        raise

