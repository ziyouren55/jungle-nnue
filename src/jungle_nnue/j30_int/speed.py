"""Paired synchronous whole-block wall times. Bind the selected path before secondary runs."""
from collections import defaultdict
from itertools import permutations
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import resource
import shutil
import statistics as stats
import time

from jungle_nnue.engine.rules import Position
from jungle_nnue.j30.benchmark import signature
from .base import LABELS, OUT, REF, atomic, dump, q16, read, require, seal, sha
from .gate import cached, gate
from .native import make
from .verify import oracle_data

PATHS=('B','FULL','DELTA')
BLOCKS=OUT/'speed'
SEED=302350


def schedule():
    jobs=[]
    for width,cap in [(12,8192),(1,8192),(8,21194)]:
        for label in LABELS if width==8 else LABELS[:2]:
            orders=list(permutations(PATHS))
            rng=random.Random(SEED)
            for rep in range(3):
                roots=list(range(144))
                rng.shuffle(roots)
                rng.shuffle(orders)
                for b,order in enumerate(orders):
                    key=f'{label}-{cap}-w{width}-r{rep+1}-b{b+1}'
                    jobs.append(dict(key=key,label=label,width=width,cap=cap,
                                     rep=rep+1,block=b+1,order=list(order),indices=roots[24*b:24*b+24]))
    return jobs


def initialize(plan,barrier):
    global PLAN, BARRIER, ENGINES
    PLAN,BARRIER,ENGINES=plan,barrier,{}


def lane_task(task):
    job,mode,lane=task
    cpu=PLAN['cpus'][lane]
    os.sched_setaffinity(0,{cpu})
    require(os.sched_getaffinity(0)=={cpu},'affinity')
    label,cap=job['label'],job['cap']
    batch=[(j,Position.from_dict(REF['roots'][j]['pos'])) for j in job['indices'][lane::job['width']]]
    cold=None
    if mode not in ENGINES:
        t=time.perf_counter()
        e=make(label,mode,PLAN)
        if mode=='B':
            require(e.identity['simd_backend']=='avx2','B SIMD')
        ENGINES[mode]=e
        cold=time.perf_counter()-t
    eng=ENGINES[mode]
    eng.search(batch[0][1],max_nodes=2048)
    BARRIER.wait(90)
    start=time.perf_counter()
    raw=[(j,eng.search(p,max_nodes=cap).to_dict()) for j,p in batch]
    end=time.perf_counter()
    BARRIER.wait(90)
    rows=[]
    for j,d in raw:
        c=d['cache_stats']
        require(d['root_restored'] and c['restored'] and d['tt_capacity']==50000 and d['den_extension_plies']==2,
                'search defaults or restoration')
        require(not d['evaluations'] or c['full_rows']+c['delta_rows']>0,'empty evaluator')
        row=dict(index=j,signature=signature(d) if mode=='B' else q16.semantic(d),
                 nodes=d['nodes'],evals=d['evaluations'],depth=d['completed_depth'],seconds=d['seconds'],
                 stop=d['stop_reason'],cache=c)
        if j==0:
            row['sample']=d
        rows.append(row)
    return dict(cpu=cpu,lane=lane,start=start,end=end,cold=cold,rows=rows,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def environment():
    mhz=[float(s.split(':')[1]) for s in Path('/proc/cpuinfo').read_text().splitlines()
         if s.startswith('cpu MHz')]
    config=Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')
    return dict(epoch=time.time(),load=os.getloadavg(),mhz=mhz,
                governor=config.read_text().strip() if config.exists() else None)


def measure(pool,job):
    require(shutil.disk_usage(OUT).free>2**30,'disk space')
    runs=[]
    for mode in job['order']:
        before=environment()
        lanes=pool.map(lane_task,[(job,mode,i) for i in range(job['width'])],chunksize=1)
        wall=max(a['end'] for a in lanes)-min(a['start'] for a in lanes)
        runs.append(dict(mode=mode,wall=wall,lanes=lanes,before=before,after=environment()))
    return dict(job=job,runs=runs)


def check_block(doc,job,plan,oracle):
    require(doc['job']==job and [r['mode'] for r in doc['runs']]==job['order'],'job')
    for run in doc['runs']:
        mode=run['mode']
        lanes=run['lanes']
        require(len(lanes)==job['width'] and run['wall']>0 and
                run['wall']==max(a['end'] for a in lanes)-min(a['start'] for a in lanes),'timing')
        for i,lane in enumerate(lanes):
            require(lane['lane']==i and lane['cpu']==plan['cpus'][i] and
                    [r['index'] for r in lane['rows']]==job['indices'][i::job['width']],'coverage')
            for r in lane['rows']:
                j=r['index']
                target=(REF['roots'][j]['signatures'][job['label']][str(job['cap'])] if mode=='B'
                        else oracle['rows'][j]['semantic_sha256'])
                require(r['signature']==target,(job['key'],mode,j,'signature'))


def choose(docs):
    walls=defaultdict(float)
    for d in docs:
        j=d['job']
        if j['width']==12:
            for r in d['runs']:
                walls[j['label'],j['rep'],r['mode']]+=r['wall']
    lines={}
    scores={}
    for m in PATHS[1:]:
        lines[m]={l:[walls[l,i,'B']/walls[l,i,m] for i in range(1,4)] for l in LABELS[:2]}
        scores[m]=math.sqrt(math.prod(stats.median(x) for x in lines[m].values()))
    return dict(ratios=lines,score=scores,
                choice='DELTA' if scores['DELTA']>scores['FULL']*1.03 else 'FULL')


def run_speed(run=False):
    plan,gate_id=gate()
    jobs=schedule()
    config=dict(gate=gate_id,code=sha(Path(__file__).read_bytes()),jobs=jobs,seed=SEED,warm_nodes=2048,
                selection='geometric mean of two per-seed median paired whole-round ratios at w12, FULL within 3%')
    if run:
        seal(OUT/'schedule.json',config)
    require(read(OUT/'schedule.json')==config,'schedule')
    ident=sha(dump(config))
    ctx=mp.get_context('spawn')
    docs=[]
    for i in range(0,len(jobs),18):
        group=jobs[i:i+18]
        label,cap,w=(group[0][k] for k in ['label','cap','width'])
        oracle=oracle_data(plan,label,cap)
        pool=None
        try:
            for job in group:
                path=BLOCKS/(job['key']+'.json.gz')
                def compute():
                    nonlocal pool
                    if pool is None:
                        pool=ctx.Pool(w,initializer=initialize,initargs=(plan,ctx.Barrier(w)))
                    d=measure(pool,job)
                    check_block(d,job,plan,oracle)
                    return d
                doc=cached(path,sha(dump([ident,job])),compute if run else None)
                check_block(doc,job,plan,oracle)
                docs.append(doc)
                if run:
                    atomic(OUT/'STATE.json',dump(dict(stage='timing',complete=len(docs),total=len(jobs),
                                                     last=job['key'],epoch=time.time())))
                    if len(docs)%6==0:
                        print(time.strftime('%T'),job['key'],len(docs),'/',len(jobs),flush=True)
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
        if len(docs)==36:
            lock=choose(docs)
            lock.update(schedule=ident,library=plan['build']['libs']['avx2-speed']['sha256'],
                        models={l:plan['pins'][l] for l in LABELS[:2]},
                        blocks=[sha((BLOCKS/(j['key']+'.json.gz')).read_bytes()) for j in jobs[:36]])
            if run:
                seal(OUT/'selection.json',lock)
            require(read(OUT/'selection.json')==lock,'choice')
    require({f.name for f in BLOCKS.glob('*.receipt')}==
            {j['key']+'.json.gz.receipt' for j in jobs},'extra blocks')
    if run:
        atomic(OUT/'STATE.json',dump(dict(stage='timing_complete',complete=len(docs),total=len(jobs),
                                         epoch=time.time())))
    return plan,docs,lock


if __name__=='__main__':
    run_speed(True)

