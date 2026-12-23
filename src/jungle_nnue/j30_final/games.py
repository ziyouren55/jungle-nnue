"""G1 verification workers. Each evaluation uses a fresh search context and TT."""
import os
import time
from pathlib import Path

from jungle_nnue.c23.logic import family, outcome, probability, replay
from jungle_nnue.engine.rules import Move, initial_position, play, adjudicate
from jungle_nnue.j30.benchmark import OLD, ref_game
from jungle_nnue.j30_int.base import REF, q16, require, seal, read, dump, sha
from jungle_nnue.j30_int.native import make as floating
from jungle_nnue.j30_stack.native import Stack, make as integer
from .prepare import OUT

SEEDS=(2521,2522)
MODES=('B','LOCAL')
CAP=8192


def setup(plan, cpus, mode, lanes, barrier):
    global engines, identity
    cpu=lanes.get(timeout=100)
    os.sched_setaffinity(0,{cpu})
    identity=plan['run_id']
    engines={}
    for seed in SEEDS:
        label=f'G1-{seed}'
        for path in mode:
            eng=(integer(plan['libs'],label,'LOCAL') if path=='LOCAL' else
                 floating(label,path,plan['libs']['old']))
            engines[seed,path]=eng
            r=eng.search(initial_position(),max_nodes=2048)
            require(r.completed_depth and r.cache_stats['restored'],'worker warmup')
    barrier.wait(180)


def search(p,seed,mode,cap=CAP,clock=False,semantic=False):
    opts=dict(max_nodes=cap) if not clock else dict(time_limit=.1,max_nodes=2000000)
    t0=time.perf_counter()
    d=engines[seed,mode].search(p,**opts).to_dict()
    wall=time.perf_counter()-t0
    require(d['root_restored'] and d['cache_stats']['restored'] and d['completed_depth'] and
            d['iterations'][-1]['value']==d['value'] and d['pv'][0]==d['move'] and
            d['tt_capacity']==50000 and d['den_extension_plies']==2 and 0<d['nodes']<=opts['max_nodes']
            and d['stop_reason'] in ('max_depth','node_budget','proven_win','proven_loss','time_budget')
            and (clock or d['stop_reason']!='time_budget'),'incomplete search')
    kind=d['stop_reason'] if d['stop_reason'].startswith('proven') else 'exact'
    probability(d['value'],kind)
    item=dict(actor=mode,side=p.side,depth=d['completed_depth'],v=d['value'],kind=kind,
              move=d['move'],nodes=d['nodes'],evals=d['evaluations'],reason=d['stop_reason'],
              pv=d['pv'],den=d['extension_triggers'],seconds=d['seconds'],wall=wall)
    if semantic:
        item['signature']=q16.semantic(d)
    return item


def start(moves):
    p=initial_position()
    for m in moves:
        p=play(p,Move(*m))
    require(p.ply==16 and not adjudicate(p),'opening')
    return p


def changes(b,q):
    return dict(move=b['move']!=q['move'],pv=b['pv']!=q['pv'],depth=b['depth']!=q['depth'],
                nodes=b['nodes']!=q['nodes'],proof=b['kind']!=q['kind'],
                threshold=(abs(b['v'])>.85)!=(abs(q['v'])>.85))


def compare(p,seed,cap):
    b,s,q=[search(p,seed,m,cap,semantic=True) for m in ('B','SIM','LOCAL')]
    require(s['signature']==q['signature'],('SIM mismatch',seed,p.to_dict(),cap,s,q))
    return dict(nodes=cap,B=b,LOCAL=q,sim_hash=s['signature'],changes=changes(b,q),
                dq=abs(q16.expected(b['v'])-q16.expected(q['v'])))


def holdout(job,p):
    turns=[]
    samples=[]
    while p.ply<=120 and not adjudicate(p):
        if p.ply in (18,60,120):
            for seed in SEEDS:
                f=engines[seed,'B'].evaluator.trace(p)
                sim=engines[seed,'SIM'].evaluator.trace(p)
                st=Stack(engines[seed,'LOCAL'].evaluator,p)
                try:
                    require(sim==st.trace(),'static SIM mismatch')
                finally:
                    st.close()
                a,b=f['probabilities'],sim['probabilities']
                one=compare(p,seed,CAP)
                extra=compare(p,seed,4*CAP) if any(one['changes'].values()) else None
                samples.append(dict(family=job['family'],ply=p.ply,seed=seed,position=p.to_dict(),
                    key=family(p),fp=a,quant=b,wdl_error=[abs(x-y) for x,y in zip(a,b)],
                    static_dq=abs((a[0]-a[1])-(b[0]-b[1]))*.5,one=one,extra=extra))
        if p.ply==120:
            break
        r=search(p,job['seed'],'B')
        turns.append(r)
        p=play(p,Move(*r['move']))
    end=adjudicate(p)
    return dict(samples=samples,turns=turns,final_ply=p.ply,end=end.to_dict() if end else None)


def forced(job,p):
    ref=ref_game(OLD/'raw/train',job['key'],job['sha'])
    turns=[]
    for i,t in enumerate(ref['turns']):
        b=search(p,job['seed'],'B')
        require(all(b[k]==t[k] for k in ('v','move','depth','nodes','evals','reason','pv','den')),
                ('old replay',job['family'],i))
        q=search(p,job['seed'],'LOCAL')
        turns.append(dict(B=b,LOCAL=q,changes=changes(b,q)))
        p=play(p,Move(*t['move']))
    require(adjudicate(p).to_dict()==ref['end'],'historical terminal')
    return dict(turns=turns,end=ref['end'])


def game(job,p):
    stage=job['stage']
    collect=stage=='pilot'
    turns=[]
    moves=job['prefix'].copy()
    while not (end:=adjudicate(p)):
        mode=job['mode'] if collect else ('LOCAL' if p.side==job['side'] else 'B')
        t=search(p,job['seed'],mode,clock=stage=='clock')
        turns.append(t)
        if collect and len(turns)==1 and abs(t['v'])>.85:
            break
        moves.append(t['move'])
        p=play(p,Move(*t['move']))
    return dict(turns=turns,moves=moves,reject=end is None,end=end.to_dict() if end else None,
                result=outcome(end.winner,job['side']) if end else None)


def worker(task):
    job,path=task
    p=start(job['prefix'])
    a=time.perf_counter()
    stage=job['stage']
    if stage=='holdout':
        data=holdout(job,p)
    elif stage=='replay':
        data=forced(job,p)
    elif stage in ('smoke','calibration'):
        data=dict(turns=[search(p,job['seed'],mode,clock=stage=='calibration')
                         for _ in range(3) for mode in job['order']])
    else:
        data=game(job,p)
    x=dict(**job,**data,run_id=identity,elapsed=time.perf_counter()-a)
    f=Path(path)
    seal(f,x)
    require(read(f)==x,'write verification')
    return dict(file=f.name,sha=sha(f.read_bytes()),bytes=f.stat().st_size,seconds=x['elapsed'],
                decisions=len(x['turns']))

