"""J31 WSL. One machine, no model or training writes. Uses the sealed J30 runtime."""
import itertools, os, json, time, sys, random, statistics, math, hashlib
from pathlib import Path
from collections import Counter
import multiprocessing as mp
import numpy as np
from jungle_nnue.j30_final import run as j, games as g
from jungle_nnue.j30_int.base import MODELS,q16,REF,sha,dump,read,seal,atomic,require
from jungle_nnue.j30.benchmark import signature
from jungle_nnue.c23.logic import opening,family
from jungle_nnue.engine.rules import Position,play,initial_position,Move
from jungle_nnue.j30_final.prepare import historical
import dispatch

HOST=Path(os.environ['J31_ROOT'])
OLD=j.OUT
W=HOST/'research'
PLAN=read(OLD/'plan.json')
MODES=['B','FULL','LOCAL']
SEEDS=(2521,2522)
def status(step,**details):
    s=dict(step=step,at=j.now(),**details)
    print(s,flush=True)
    atomic(W/'progress.json',dump(s))

def schedule():
    seq=[]
    for width in [1,12]:
        for seed in SEEDS:
            orders=list(itertools.permutations(MODES))
            for rep in range(3):
                indices=list(range(144))
                random.Random(319100+rep).shuffle(indices)
                for k in range(6):
                    seq.append(dict(width=width,seed=seed,rep=rep,block=k,indices=indices[k*24:k*24+24],
                                    order=list(orders[(k+rep)%6])))
    return seq

def init(lanes,barrier):
    global engines,lane,sync,oracles
    lane,core=lanes.get(timeout=60)
    os.sched_setaffinity(0,{core})
    sync=barrier
    engines={}
    oracles={}
    for s in SEEDS:
        label='G1-'+str(s)
        oracles[s]=read(MODELS/(label+'-8192-oracle.json'))['rows']
        for m in MODES:
            engines[s,m]=(g.floating(label,m,PLAN['libs']['old']) if m=='B' else g.integer(PLAN['libs'],label,m))
def bench(task):
    job,mode=task
    s=job['seed']
    eng=engines[s,mode]
    roots=[(i,Position.from_dict(REF['roots'][i]['pos'])) for i in job['indices'][lane::job['width']]]
    eng.search(roots[0][1],max_nodes=2048)
    sync.wait(100)
    c=start=time.perf_counter()
    cpu=time.process_time()
    data=[]
    for i,p in roots:
        v=eng.search(p,max_nodes=8192)
        mid=time.perf_counter()
        t=v.to_dict()
        end=time.perf_counter()
        data.append((i,t,end-c,end-mid))
        c=end
    stop=time.perf_counter()
    cpu=time.process_time()-cpu
    sync.wait(100)
    rows=[]
    for i,t,wall,convert in data:
        h=signature(t) if mode=='B' else q16.semantic(t)
        ref=REF['roots'][i]['signatures']['G1-'+str(s)]['8192'] if mode=='B' else oracles[s][i]['semantic_sha256']
        require(h==ref,('search signature',s,i,mode))
        rows.append(dict(i=i,digest=h,nodes=t['nodes'],depth=t['completed_depth'],elapsed=wall,
                         engine=t['seconds'],convert=convert))
    return dict(lane=lane,start=start,stop=stop,cpu=cpu,rows=rows)

def timing():
    jobs=schedule()
    cfg=dict(run=PLAN['run_id'],jobs=jobs,code=sha(Path(__file__).read_bytes()),budget=8192)
    seal(W/'timing-plan.json',cfg)
    ctx=mp.get_context('spawn')
    sums=Counter()
    for width in (1,12):
        lanes=ctx.Queue()
        for lane,cpu in enumerate(PLAN['cpus'][:width]):
            lanes.put((lane,cpu))
        with ctx.Pool(width,initializer=init,initargs=(lanes,ctx.Barrier(width))) as pool:
            for i,job in enumerate(jobs):
                if job['width']!=width:continue
                path=W/'blocks'/f'{i:03}.json'
                if not path.exists():
                    require(not (W/'STOP').exists(),'pause')
                    runs={}
                    for mode in job['order']:
                        group=pool.map_async(bench,[(job,mode)]*width,chunksize=1).get(timeout=160)
                        runs[mode]=group
                    seal(path,dict(job=job,runs=runs))
                item=read(path)
                require(item['job']==job and set(item['runs'])==set(MODES),'roster')
                for mode,rows in item['runs'].items():
                    require(sorted(r['lane'] for r in rows)==list(range(width)) and
                            sorted(z['i'] for r in rows for z in r['rows'])==sorted(job['indices']),'block')
                    sums[width,job['seed'],job['rep'],mode]+=max(r['stop'] for r in rows)-min(r['start'] for r in rows)
                if i%6==5:status('bench',block=i+1,total=72)
    output=[]
    for w,s in itertools.product((1,12),SEEDS):
        sec={m:[sums[w,s,i,m] for i in range(3)] for m in MODES}
        ratio={m:[a/b for a,b in zip(sec[m],sec['LOCAL'])] for m in MODES[:2]}
        output.append(dict(width=w,seed=s,seconds=sec,ratios=ratio,median={m:statistics.median(v) for m,v in ratio.items()}))
    seal(W/'timing.json',output)
    print(output,flush=True)

def freeze():
    require(j.freeze()==PLAN,'J30 plan')
    d=read(HOST/'issue/detached-check.json')
    require(d['zip']==sha((HOST/'issue/G1-M4-start.zip').read_bytes()),'private bundle')
    if (W/'book.json.gz').exists():
        b=read(W/'book.json.gz')
        require(b['zip']==d['zip'] and b['code']==sha(Path(__file__).read_bytes()),'research queue')
        return b
    status('freeze_independent')
    hist,epoch=dispatch.history([])
    mac=read(HOST/'issue/candidate.json')
    require(mac['epoch']==epoch,'historic version')
    q,keys=dispatch.queue(hist,epoch,d['release'],310401,64)
    require(q==mac and b''.join(sorted(bytes.fromhex(k) for k in keys))==(HOST/'issue/reserved.bin').read_bytes(),'Mac reservations')
    hist.update(bytes.fromhex(k) for k in keys)
    groups={}
    held=set()
    for name,seed,n in [('pilot',319101,256),('calibration',319102,16),('clock',319103,256)]:
        q,keys=dispatch.queue(hist,epoch,d['release'],seed,n)
        groups[name]=[dict(family=r['id'],seed=r['seed'],prefix=r['prefix'],
                           keys=[family(p) for p in opening(r['seed']).positions[9:]]) for r in q['jobs']]
        hist.update(bytes.fromhex(k) for k in keys)
        held.update(keys)
    blob=b''.join(sorted(bytes.fromhex(k) for k in held))
    atomic(W/'study-reserved.bin',blob)
    doc=dict(queues=groups,epoch=epoch,zip=d['zip'],reserved=sha(blob),code=sha(Path(__file__).read_bytes()))
    seal(W/'book.json.gz',doc)
    return doc

def bind(book):
    j.OUT=W
    j.STOP=W/'STOP'
    b=dict(PLAN)
    b['run_id']=sha(dump([PLAN['run_id'],book,sha(Path(__file__).read_bytes())]))
    return b

def pilot():
    book=freeze()
    status('load_protection')
    hist,epoch=dispatch.history([HOST/'issue/reserved.bin'])
    plan=bind(book)
    seal(W/'pilot-binding.json',dict(id=plan['run_id'],epoch=epoch,count=len(hist)))
    status('selfplay',attempts=512)
    j.stage_run(plan,book,'pilot','LOCAL-1',12,'LOCAL',1,j.History(hist))
    status('pilot_complete')

if __name__=='__main__':
    require(j.freeze()==PLAN,'frozen')
    if sys.argv[1]=='bench':timing()
    elif sys.argv[1]=='pilot':pilot()
    else:raise ValueError('mode')

