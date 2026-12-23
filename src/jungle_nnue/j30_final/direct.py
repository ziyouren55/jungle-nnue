"""Direct B / LOCAL comparison, same regular historical roots and paired round statistic."""
import itertools
import multiprocessing as mp
import os
from pathlib import Path
import random
import statistics
import time
from jungle_nnue.j30_int.base import KIT, REF, MODELS, read, sha, dump, seal, require, q16
from jungle_nnue.j30_int.native import make as floating
from jungle_nnue.j30_stack.native import make as integer
from jungle_nnue.j30.benchmark import signature
from jungle_nnue.j30_final.run import OUT,CAP,SEEDS,MODES
from jungle_nnue.engine.rules import Position


def queue():
    jobs=[]
    for seed in SEEDS:
        for rep in range(1,4):
            indices=list(range(144))
            random.Random(302358+rep).shuffle(indices)
            for b in range(6):
                order=list(MODES if (rep+b+seed)%2 else reversed(MODES))
                jobs.append(dict(seed=seed,rep=rep,block=b,indices=indices[24*b:24*b+24],order=order))
    return jobs


def init(plan,lanes,barrier):
    global ENGINES,LANE,BARRIER,ORACLES
    LANE,core=lanes.get(timeout=30)
    os.sched_setaffinity(0,{core})
    BARRIER=barrier
    ENGINES={}
    ORACLES={}
    for seed in SEEDS:
        label=f'G1-{seed}'
        ENGINES[seed,'B']=floating(label,'B',plan['libs']['old'])
        ENGINES[seed,'LOCAL']=integer(plan['libs'],label,'LOCAL')
        ORACLES[seed]=read(MODELS/(label+'-8192-oracle.json'))['rows']


def worker(args):
    job,mode=args
    s=job['seed']
    e=ENGINES[s,mode]
    roots=[(i,Position.from_dict(REF['roots'][i]['pos'])) for i in job['indices'][LANE::12]]
    e.search(roots[0][1],max_nodes=2048)
    BARRIER.wait(120)
    a=time.perf_counter()
    results=[(i,e.search(p,max_nodes=CAP).to_dict()) for i,p in roots]
    b=time.perf_counter()
    BARRIER.wait(120)
    rows=[]
    for i,d in results:
        h=signature(d) if mode=='B' else q16.semantic(d)
        target=REF['roots'][i]['signatures'][f'G1-{s}'][str(CAP)] if mode=='B' else ORACLES[s][i]['semantic_sha256']
        require(h==target,'direct timing signature')
        rows.append([i,h,d['nodes'],d['seconds']])
    return dict(lane=LANE,start=a,end=b,rows=rows)


def benchmark(plan):
    cfg=dict(run=plan['run_id'],jobs=queue(),code=sha(Path(__file__).read_bytes()))
    seal(OUT/'direct-plan.json',cfg)
    ctx=mp.get_context('spawn')
    lanes=ctx.Queue()
    for i,core in enumerate(plan['cpus']):
        lanes.put((i,core))
    wall={}
    data=[]
    with ctx.Pool(12,initializer=init,initargs=(plan,lanes,ctx.Barrier(12))) as pool:
        for i,j in enumerate(cfg['jobs']):
            p=OUT/'direct'/f'{i:02}.json'
            if not p.exists():
                runs=[]
                for mode in j['order']:
                    group=pool.map_async(worker,[(j,mode)]*12,chunksize=1).get(timeout=160)
                    runs.append(dict(mode=mode,lanes=group))
                seal(p,dict(job=j,runs=runs))
            rec=read(p)
            require(rec['job']==j and [r['mode'] for r in rec['runs']]==j['order'],'direct block')
            for r in rec['runs']:
                g=r['lanes']
                require(sorted(a['lane'] for a in g)==list(range(12)) and
                        all([x[0] for x in a['rows']]==j['indices'][a['lane']::12] for a in g),'direct lanes')
                seconds=max(a['end'] for a in g)-min(a['start'] for a in g)
                key=j['seed'],j['rep'],r['mode']
                wall[key]=wall.get(key,0)+seconds
            data.append(rec)
    ratios={str(s):[wall[s,i,'B']/wall[s,i,'LOCAL'] for i in (1,2,3)] for s in SEEDS}
    return dict(ratios=ratios,medians={k:statistics.median(v) for k,v in ratios.items()}),data

