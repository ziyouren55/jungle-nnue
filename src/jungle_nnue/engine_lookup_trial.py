"""Paired E1a engine experiment. No change to the default evaluator."""
from copy import copy
import json
from pathlib import Path
import sys
import time
import subprocess
import platform
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from statistics import mean, median

from . import engine_baseline as e0
from .engine.benchmark import require, decide, audit, signature
from .engine.context import observation
from .engine.rules import Position, adjudicate
from .engine.verification import replay
from .pikafish_transfer.relations_v3 import extract
from .pikafish_transfer.terrain_lookup import extract_terrain, terrain_lookup

ROOT=e0.ROOT
CONFIG=ROOT/'configs/experiments/engine-search/e1a.json'
CFG=e0.read(CONFIG)
BASE=ROOT/CFG['out']
STOP=BASE/'STOP'
SPEC=dict(mode='terrain',mirror=True,hidden=512)
ARMS=('reference','lookup')


def check_state(state):
    p=Position.from_dict(state)
    rec=observation(p,check_terminal=False)
    require(extract(rec,SPEC)==extract_terrain(rec,SPEC),'features or mirror differ')
    if adjudicate(p) is None:
        for name in ('H0','M1'):
            require(MODELS['reference'][name].predict(rec)==MODELS['lookup'][name].predict(rec),
                    'WLD differs')


def features():
    count=0
    for i in range(8):
        record=e0.read(e0.artifact(('game',i)))
        require(record['run']==PARENT and record['check']==e0.digest(record['data']),'old game changed')
        for state in replay(record['data']['log']):
            check_state(state)
            count+=1
    for row in CASES['roots']+CASES['tactics']:
        check_state(row['position'])
        count+=1
    return count


def schedule(i):
    for rep in range(CFG['repeats']):
        for profile in CFG['profiles']:
            for arm in ARMS[::(-1 if (rep+i//4)%2 else 1)]:
                yield rep,profile,arm


def init(queue):
    os.sched_setaffinity(0,{queue.get()})
    p=Position.from_dict(CASES['roots'][0]['position'])
    for arm in ARMS:
        decide(p,MODELS[arm]['M1'],e0.LIMITS)


def worker(i,verify):
    path=BASE/f'root-{i:03}.json'
    state=CASES['roots'][i]['position']
    p=Position.from_dict(state)
    old=e0.read(e0.artifact(('bench',i)))
    require(old['run']==PARENT and old['check']==e0.digest(old['data']),'E0 hash mismatch')
    fixed=next(signature(x['result']) for x in old['data'] if x['profile']=='nodes960')
    if path.exists():
        record=e0.read(path)
        data=record['data']
        require(record['run']==RUN and record['root']==i and record['check']==e0.digest(data),
                'bad root binding')
    else:
        require(not verify,'incomplete run')
        data=[]
        for rep,profile,arm in schedule(i):
            if STOP.exists():
                return None
            decision=decide(p,MODELS[arm]['M1'],e0.CFG['profiles'][profile])
            data.append(dict(rep=rep,profile=profile,arm=arm,**decision))
    require([(x['rep'],x['profile'],x['arm']) for x in data]==list(schedule(i)),'pair mismatch')
    metrics=[]
    for x in data:
        name=x['profile']
        r=audit(state,x,e0.CFG['profiles'][name],PORTABLE['M1'])
        if name=='nodes960':
            require(signature(r)==fixed, 'fixed-node divergence at '+str(i))
        metrics.append((name,x['arm'],x['elapsed'],r['nodes'],r['completed_depth']))
    if not path.exists():
        e0._write(path,dict(run=RUN,root=i,data=data,check=e0.digest(data)))
    return metrics


def summarize(rows):
    stats={}
    for profile in CFG['profiles']:
        info={}
        for arm in ARMS:
            vals=[(s,n,d) for i in sorted(rows) for k,a,s,n,d in rows[i] if (k,a)==(profile,arm)]
            times=sorted(1000*x[0] for x in vals)
            info[arm]=dict(count=len(vals),median_ms=median(times),p95_ms=times[int(.95*len(times))],
                           nps=sum(x[1] for x in vals)/sum(times)*1000,
                           mean_nodes=mean(x[1] for x in vals),median_depth=median(x[2] for x in vals),
                           depth3_rate=mean(int(x[2]>=3) for x in vals))
        if profile=='nodes960':
            ratios=[]
            for i in sorted(rows):
                times={arm:[s for k,a,s,_,_ in rows[i] if a==arm and k==profile] for arm in ARMS}
                ratios.append(median(times['lookup'])/median(times['reference']))
            info['median_root_ratio']=median(ratios)
            info['faster_roots']=sum(x<1 for x in ratios)
            info['tail_ratio']=info['lookup']['p95_ms']/info['reference']['p95_ms']
            info['screen']=bool(info['median_root_ratio']<=CFG['max_median_ratio'] and
                                info['tail_ratio']<=CFG['max_p95_ratio'])
        stats[profile]=info
    return stats


def run(lease=None):
    verify=lease is None
    count=features()
    print('features checked',count,flush=True)
    tactics={}
    for key in ('H0','M1'):
        scores=[]
        for i,row in enumerate(CASES['tactics']):
            if not verify and STOP.exists():
                return
            d=decide(Position.from_dict(row['position']),MODELS['lookup'][key],e0.CFG['profiles']['nodes960'])
            result=audit(row['position'],d,e0.CFG['profiles']['nodes960'],PORTABLE[key])
            ref=e0.read(e0.artifact(('tactic',i)))
            require(ref['run']==PARENT and ref['check']==e0.digest(ref['data']),'old tactics')
            baseline=next(x['result'] for x in ref['data'] if x['model']==key)
            require(signature(result)==signature(baseline),'tactical mismatch')
            scores.append(result['move'] in row['answers'])
            if lease:
                lease.pulse(stage='tactics',actor=key,done=i+1)
        tactics[key]=[sum(scores[:18]),sum(scores[18:])]
    ctx=mp.get_context('fork')
    queue=ctx.Queue()
    for cpu in e0.CFG['cores']:
        queue.put(cpu)
    results={}
    with ProcessPoolExecutor(max_workers=len(e0.CFG['cores']),mp_context=ctx,
                             initializer=init,initargs=(queue,)) as pool:
        for group in (range(16),range(16,128)):
            pending={pool.submit(worker,i,verify):i for i in group}
            while pending:
                done,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                for f in done:
                    i=pending.pop(f)
                    try:
                        results[i]=f.result()
                    except Exception as exc:
                        if not verify:
                            STOP.touch()
                            e0._write(BASE/f'failure-{time.time_ns()}.json',dict(root=i,error=repr(exc)))
                        raise
                if lease and lease.pulse(stage='paired',done=len(results),total=128):
                    return
            print('checked',len(results),'roots',flush=True)
    out=dict(run=RUN,states=count,tactics=tactics,stats=summarize(results))
    if verify:
        require(e0.read(BASE/'summary.json')==out,'summary changed')
        print('verified E1a')
    else:
        e0.immutable(BASE/'summary.json',out)
        lease.pulse(stage='complete')


def main(action):
    global MODELS, PORTABLE, CASES, RUN, PARENT
    if action in ('status','pause'):
        if action=='pause':
            STOP.touch()
        if (BASE/'status.json').exists():
            data=e0.read(BASE/'status.json')
            print(data['state'],data['progress'],time.ctime(data['heartbeat']))
        return
    require(action in ('run','verify') and __debug__ and e0.committed_config(ROOT,CONFIG)==CFG,'runtime')
    require(e0.sha256_file(e0.BASE/'cases.json')==CFG['base_cases_sha256'] and
            e0.sha256_file(e0.BASE/'summary.json')==CFG['baseline_summary_sha256'],'parent changed')
    PARENT=e0.read(e0.BASE/'summary.json')['run']
    CASES=e0.read(e0.BASE/'cases.json')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    identity=dict(revision=revision,config=e0.sha256_file(CONFIG),python=sys.version,system=platform.platform())
    RUN=e0.digest(identity)
    fast,PORTABLE=e0.evaluators(ROOT,CASES['players'])
    terrain_lookup()
    MODELS={'reference':fast,'lookup':{name:copy(model) for name,model in fast.items()}}
    for model in MODELS['lookup'].values():
        model.transfer_extract=extract_terrain
    if action=='verify':
        run()
    else:
        with e0.Session(BASE,identity,CFG['seconds']) as lease:
            run(lease)


if __name__=='__main__':
    main(sys.argv[1])
