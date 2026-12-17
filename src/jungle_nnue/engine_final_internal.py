"""32-game same-M1 internal screen; new openings, frozen opt-in engines, no training."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os,subprocess,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .engine_all_screen import ROOT,write,ref,checksum
from . import playground_simd as assets
from .engine.profiles import VECTOR,WINDOW
from .engine.rules import Position,Move,adjudicate
from .engine.game import Game
from .engine.verification import replay
from .restart_matches import make_openings,_family

OUT=ROOT/'artifacts/runs/engine-search/all-final-internal-v1'
CORES=(0,2,4,6,8,10,12,14)
LIMITS=dict(max_depth=64,max_nodes=2000000,time_limit=.1,tt_capacity=50000)
_ENGINES={};_PORTABLE=None;_PROTOCOL=None
def initialize():
    global _PORTABLE,_PROTOCOL
    ident=mp.current_process()._identity
    os.sched_setaffinity(0,{CORES[(ident[-1]-1)%len(CORES)] if ident else 22})
    for name,backend in (('old',VECTOR),('new',WINDOW)):
        p=assets.frozen_binding(ROOT,backend,'M1');ev=assets.evaluator(ROOT,p,'M1');_ENGINES[name]=assets.make_searcher(ev,backend);_PROTOCOL=p
    source=p['models']['M1']['source'];_PORTABLE=assets.portable_model(str(ROOT),source['path'],source['sha256'])
def play_task(task):
    index,opening,bound=task;game=Game.replay(opening['log']);players=('new','old') if index%2==0 else ('old','new');turns=[];start=perf_counter()
    while adjudicate(game.position) is None:
        if perf_counter()-start>120:raise TimeoutError('internal game watchdog')
        pos=game.position;actor=players[int(pos.side==-1)];engine=_ENGINES[actor];before=perf_counter();result=engine.search(pos,**LIMITS).to_dict();d=dict(result=result,elapsed=perf_counter()-before,native_identity=engine.identity)
        assets.audit_bound(pos.to_dict(),d,LIMITS,_PORTABLE,engine.identity,512-len(_PROTOCOL['unsafe_columns']['M1']));turns.append(dict(actor=actor,**d));game.push(Move(*result['move']))
    log=game.to_dict();replay(log);r=dict(id=index,binding=bound,sides=players,opening_seed=opening['seed'],log=log,turns=turns,cpu=sorted(os.sched_getaffinity(0)),seconds=perf_counter()-start)
    write(OUT/f'game-{index:03}.json',dict(data=r,sha256=checksum(r)));return index
def history():
    blocked=set();inputs=[]
    initial=ROOT/'artifacts/runs/engine-search/v2-vector-field-v1/blocked.json'
    blocked.update(assets.read(initial));inputs.append(ref(initial))
    for folder in ('v2-vector-field-v1','v2-time-sweep-v1','v2-misty5-v1','v2-d10-self-v1'):
        for file in sorted((ROOT/'artifacts/runs/engine-search'/folder).glob('game-*.json')):
            item=assets.read(file);item=item.get('data',item);log=item.get('log')
            if log:blocked.update(_family(Position.from_dict(s)) for s in replay(log)[9:]);inputs.append(ref(file))
    cases=ROOT/'artifacts/runs/engine-search/e0-v1/cases.json'
    blocked.update(_family(Position.from_dict(r['position'])) for r in assets.read(cases)['roots']);inputs.append(ref(cases))
    return blocked,inputs
def run():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze internal screen first')
    OUT.mkdir(parents=True,exist_ok=False);start=perf_counter();blocked,inputs=history();book=make_openings(dict(opening_seed=74370000,opening_plies=16,opening_count=24),blocked);write(OUT/'blocked.json',sorted(blocked));write(OUT/'openings.json',book)
    p=assets.frozen_binding(ROOT,WINDOW,'M1');q=assets.frozen_binding(ROOT,VECTOR,'M1')
    meta=dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source=ref(Path(__file__)),models=p['models']['M1'],new=p['library'],old=q['library'],limits=LIMITS,cores=CORES,history_inputs=inputs,blocked=ref(OUT/'blocked.json'),openings=ref(OUT/'openings.json'),families=16,reserve=8,gate='exploratory only; no promotion or external protection',budget_seconds=1200)
    write(OUT/'manifest.json',meta);bound=assets.digest((OUT/'manifest.json').read_bytes());accepted=[];excluded=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=initialize) as pool:
        for first,last in ((0,16),(16,24)):
            pending=[(2*i+s,book['games'][i],bound) for i in range(first,last) for s in (0,1)]
            if first:pending=pending[:2*(16-len(accepted))]
            for index in pool.map(play_task,pending):print('internal',index,flush=True)
            for i in range(first,first+len(pending)//2):
                logs=[assets.read(OUT/f'game-{2*i+s:03}.json')['data']['log'] for s in (0,1)]
                overlap=any(_family(Position.from_dict(st)) in blocked for log in logs for st in replay(log)[9:])
                (excluded if overlap else accepted).append(i)
            if len(accepted)>=16:break
            if perf_counter()-start>1200:raise TimeoutError('internal batch watchdog')
    if len(accepted)<16:raise ValueError('insufficient independent families; preserve all games')
    summarize(accepted[:16],excluded,perf_counter()-start)
def summarize(accepted,excluded,seconds,save=True):
    scores=[];wdl=[0,0,0];decisions=0;search_seconds=0.
    for i in accepted:
        family=[]
        for s in (0,1):
            d=assets.read(OUT/f'game-{2*i+s:03}.json')['data'];winner=d['log']['result']['winner'];value=.5 if not winner else float(d['sides'][int(winner==-1)]=='new');family.append(value);wdl[0 if value==1 else 1 if value==.5 else 2]+=1;decisions+=len(d['turns']);search_seconds+=sum(t['result']['seconds'] for t in d['turns'])
        scores.append(sum(family)/2)
    rng=np.random.default_rng(74370);draws=rng.choice(scores,(20000,len(scores))).mean(axis=1);ci=np.quantile(draws,[.025,.975]).tolist()
    result=dict(valid_games=32,raw_games=len(list(OUT.glob('game-*.json'))),accepted_families=accepted,excluded_families=excluded,wdl=wdl,score=sum(scores)/len(scores),family_ci95=ci,decisions=decisions,search_seconds=search_seconds,used_seconds=seconds,evidence=[ref(OUT/'manifest.json')],status='internal small sample only; no formal strength or external protection claim')
    if save:write(OUT/'summary.json',result)
    return result
def verify():
    meta=assets.read(OUT/'manifest.json')
    from .engine_remaining_verify import check_ref
    check_ref(meta['source'],meta['revision'])
    bound=assets.digest((OUT/'manifest.json').read_bytes());book=assets.read(OUT/'openings.json');summary=assets.read(OUT/'summary.json');blocked=set(assets.read(OUT/'blocked.json'));initialize()
    for r in [meta['new'],meta['old'],meta['models']['source'],meta['models']['artifact'],meta['blocked'],meta['openings'],*meta['history_inputs']]:
        if assets.digest((ROOT/r['path']).read_bytes())!=r['sha256']:raise ValueError('internal input drift')
    for file in sorted(OUT.glob('game-*.json')):
        packet=assets.read(file);d=packet['data']
        if checksum(d)!=packet['sha256'] or d['binding']!=bound or d['cpu'][0] not in CORES:raise ValueError('internal game binding')
        states=replay(d['log']);off=16;opening=book['games'][d['id']//2]['log']
        if d['log']['initial']!=opening['initial'] or d['log']['moves'][:off]!=opening['moves'] or len(d['turns'])!=len(states)-1-off:raise ValueError('internal opening or complete log')
        for j,t in enumerate(d['turns'],off):
            actor=d['sides'][int(states[j]['side']==-1)]
            if t['actor']!=actor or t['result']['move']!=d['log']['moves'][j]['move']:raise ValueError('internal played move')
            assets.audit_bound(states[j],t,LIMITS,_PORTABLE,_ENGINES[actor].identity,512-len(_PROTOCOL['unsafe_columns']['M1']))
        overlap=any(_family(Position.from_dict(st)) in blocked for st in states[9:])
        if d['id']//2 in summary['accepted_families'] and overlap:raise ValueError('accepted historical collision')
    expected=summarize(summary['accepted_families'],summary['excluded_families'],summary['used_seconds'],save=False)
    if summary!=expected:raise ValueError('internal aggregation drift')
    print('verified internal',summary['raw_games'],'games',summary['decisions'],'valid decisions')
if __name__=='__main__':
    import sys
    {'run':run,'verify':verify}[sys.argv[1]]()
