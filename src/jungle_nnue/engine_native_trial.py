"""E1b independent layer checks, bounded workers and paired search measurements."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import copy
import gc
import json
import math
import os
from pathlib import Path
import resource
from statistics import median, mean
import subprocess
import sys
import time

import numpy as np

from .c12_session import Session
from .engine.benchmark import audit, require, signature
from .engine.context import observation
from .engine.native_terra import NativeEvaluator, ABI, build, digest, export_model
from .engine.native_transport import SCHEMA, request
from .engine.optimized_search import search
from .engine.rules import Position, adjudicate
from .engine.verification import replay
from .pikafish_transfer.inference import NUMERICS
from .pikafish_transfer.relation_evaluator import RelationFastEvaluator
from .pikafish_transfer.relation_inference import RelationCPU
from .pikafish_transfer.relations_v3 import extract
from .pikafish_transfer.terrain_lookup import extract_terrain

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/experiments/engine-search/e1b.json'
ARMS = ('reference','lookup','native')
SOURCES = ('engine/native/terra_f64.cpp','src/jungle_nnue/engine/native_terra.py',
           'src/jungle_nnue/engine/native_transport.py','src/jungle_nnue/engine_native_trial.py',
           'src/jungle_nnue/engine/optimized_search.py','src/jungle_nnue/engine/benchmark.py',
           'src/jungle_nnue/engine/context.py','src/jungle_nnue/engine/rules.py',
           'src/jungle_nnue/pikafish_transfer/relations_v3.py','src/jungle_nnue/pikafish_transfer/terrain_lookup.py',
           'src/jungle_nnue/leaf_transfer_matches.py','src/jungle_nnue/pikafish_transfer/relation_evaluator.py',
           'src/jungle_nnue/pikafish_transfer/relation_inference.py','src/jungle_nnue/pikafish_transfer/inference.py',
           'src/jungle_nnue/pikafish_transfer/features.py','src/jungle_nnue/pikafish_transfer/geometry.py',
           'src/jungle_nnue/pikafish_transfer/vocabulary.py','src/jungle_nnue/captures.py',
           'src/jungle_nnue/engine/game.py','src/jungle_nnue/engine/verification.py',
           'src/jungle_nnue/engine_native_matches.py')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+chr(10))
    temporary.replace(path)


def cfg():
    return read(CONFIG)


def output():
    return ROOT/cfg()['out']


def prepare():
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT).strip(),'dirty worktree')
    base = output()
    path = base/'protocol/manifest.json'
    if path.exists():
        check_manifest(path)
        return
    base.mkdir(parents=True,exist_ok=True)
    library, receipt = build(ROOT,base/'build')
    cases_path = ROOT/'artifacts/runs/engine-search/e0-v1/cases.json'
    require(digest(cases_path.read_bytes())==cfg()['base_cases_sha256'],'E0 cases changed')
    cases = read(cases_path)
    models = {}
    for name, ref in cases['players'].items():
        artifact = export_model(ROOT/ref['path'],base/'models'/name,ref['sha256'])
        models[name] = dict(source=ref,artifact=str(artifact.relative_to(ROOT)),sha256=digest(artifact.read_bytes()))
    manifest = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    config_sha256=digest(CONFIG.read_bytes()),code={p:digest((ROOT/p).read_bytes()) for p in SOURCES},
                    library=str(library.relative_to(ROOT)),build=receipt,models=models,
                    cases_sha256=digest(cases_path.read_bytes()),python=sys.version)
    write(path,manifest)
    print('prepared',manifest['revision'],flush=True)


def check_manifest(path):
    manifest = read(path)
    require(manifest['config_sha256']==digest(CONFIG.read_bytes()),'configuration changed')
    require(all(digest((ROOT/p).read_bytes())==sha for p,sha in manifest['code'].items()),'source changed')
    require(digest((ROOT/manifest['library']).read_bytes())==manifest['build']['library_sha256'],'library changed')
    require(digest((ROOT/'artifacts/runs/engine-search/e0-v1/cases.json').read_bytes())==manifest['cases_sha256'],
            'cases changed')
    return manifest


def load_models(manifest):
    models = {arm:{} for arm in ARMS}
    portable = {}
    start=time.perf_counter()
    for name, ref in manifest['models'].items():
        raw=(ROOT/ref['source']['path']).read_bytes()
        require(digest(raw)==ref['source']['sha256'],'model source changed')
        doc=json.loads(raw)
        model=RelationFastEvaluator(doc,{'kind':'relation-v3',**doc['spec']},doc['provenance'])
        models['reference'][name]=model
        models['lookup'][name]=copy(model)
        models['lookup'][name].transfer_extract=extract_terrain
        models['native'][name]=NativeEvaluator(ROOT/ref['artifact'],ROOT/manifest['library'],
                                              ref['source']['sha256'],ref['sha256'])
        portable[name]=RelationCPU(doc)
    return models,portable,time.perf_counter()-start


def reference_trace(model,position):
    spec={k:v for k,v in model.spec.items() if k!='kind'}
    item=extract(observation(position,check_terminal=False),spec)
    w=model.weights
    front=[np.clip(w['hidden_bias']+w['pieces.weight'][list(ids)].sum(axis=0),0,NUMERICS['front_clip'])
           for ids in item.views]
    product=np.concatenate([a[:256]*a[256:]/4 for a in front])
    first=model._affine(w['fc0.weight'],w['fc0.bias'],np.concatenate((product,item.context)))
    def act(x,scale):
        x=x/scale
        return np.concatenate((np.minimum(x*x,NUMERICS['activation_clip']),np.clip(x,0,NUMERICS['activation_clip'])))
    h0=act(first,2);h1=act(model._affine(w['fc1.weight'],w['fc1.bias'],h0),1)
    logits=model._affine(w['fc2.weight'],w['fc2.bias'],np.concatenate((h0,h1)))
    logits[0]+=first[-2]-first[-1];logits[1]-=first[-2]-first[-1]
    probabilities=np.exp(logits-logits.max());probabilities/=probabilities.sum()
    return dict(views=[list(x) for x in item.views],mirrored=list(item.mirrored),context=list(item.context),
                front=front,product=product,first=first,h0=h0,h1=h1,logits=logits,probabilities=probabilities)


def equal_fixed(left,right):
    a,b=signature(left),signature(right)
    require(a['completed_depth']>0 and b['completed_depth']>0,'zero completed iteration')
    error=abs(a['value']-b['value'])
    require(error<=1e-12,'fixed score differs')
    del a['value'];del b['value']
    require(a==b,'fixed move/PV/depth/nodes/evaluations differ')
    return error


def timed(position,model,limits):
    enabled=gc.isenabled();gc.disable()
    try:
        start=time.perf_counter()
        result=search(position,model,**limits).to_dict()
        return dict(result=result,elapsed=time.perf_counter()-start)
    finally:
        if enabled:gc.enable()
        gc.collect(0)


def features(cases,models,portable,with_tactics=True):
    states=[]
    base=ROOT/'artifacts/runs/engine-search/e0-v1'
    for i in range(8):
        record=read(base/f'game-{i:03}.json')
        require(record['check']==digest(json.dumps(record['data'],sort_keys=True,allow_nan=False).encode()),'E0 game hash')
        states.extend(replay(record['data']['log']))
    states.extend(row['position'] for row in cases['roots']+cases['tactics'])
    errors={};portable_error=0.
    for name in ('H0','M1'):
        maximum={key:0. for key in ('front','product','first','h0','h1','logits','probabilities')}
        for i,state in enumerate(states):
            p=Position.from_dict(state)
            a=reference_trace(models['reference'][name],p);b=models['native'][name].trace(p)
            require(a['views']==b['views'] and a['mirrored']==b['mirrored'] and a['context']==b['context'],
                    f'discrete feature/context mismatch {name}/{i}')
            for key in maximum:
                error=float(np.max(np.abs(np.asarray(a[key])-np.asarray(b[key]))))
                require(error<=1e-12,f'layer mismatch {name}/{i}/{key}: {error}')
                maximum[key]=max(maximum[key],error)
            if i<16:
                error=max(abs(x-y) for x,y in zip(portable[name].predict(observation(p,check_terminal=False)),b['probabilities']))
                require(error<=1e-12,'independent portable WLD differs');portable_error=max(portable_error,error)
        errors[name]=maximum
    tactics={};records=[]
    for name in (('H0','M1') if with_tactics else ()):
        scores=[]
        for i,row in enumerate(cases['tactics']):
            p=Position.from_dict(row['position'])
            a=timed(p,models['reference'][name],{'max_nodes':960})
            b=timed(p,models['native'][name],{'max_nodes':960})
            equal_fixed(a['result'],b['result']);audit(row['position'],b,{'max_nodes':960},portable[name])
            old=read(base/f'tactic-{i:03}.json')
            baseline=next(x['result'] for x in old['data'] if x['model']==name)
            equal_fixed(a['result'],baseline)
            scores.append(b['result']['move'] in row['answers'])
            records.append(dict(model=name,index=i,reference=a,native=b))
        tactics[name]=[sum(scores[:18]),sum(scores[18:])]
    return dict(states=len(states),errors=errors,portable_max_error=portable_error,tactics=tactics,
                tactic_records=records)


def roots(indices,cases,models):
    rows=[]
    for i in indices:
        p=Position.from_dict(cases['roots'][i]['position'])
        for arm in ARMS:models[arm]['M1'](p)
        legacy=read(ROOT/f'artifacts/runs/engine-search/e1a-v1/root-{i:03}.json')
        baseline=next(x['result'] for x in legacy['data'] if x['profile']=='nodes960' and x['arm']=='reference')
        data=[];max_error=0.
        for rep in range(cfg()['repeats']):
            order=ARMS[(rep+i)%3:]+ARMS[:(rep+i)%3]
            for profile,limits in cfg()['profiles'].items():
                group={}
                for arm in order:
                    decision=timed(p,models[arm]['M1'],limits)
                    data.append(dict(rep=rep,profile=profile,arm=arm,**decision));group[arm]=decision['result']
                if profile in ('nodes960','depth3'):
                    max_error=max(max_error,equal_fixed(group['reference'],group['native']),
                                  equal_fixed(group['reference'],group['lookup']))
                if profile=='nodes960':equal_fixed(group['reference'],baseline)
        leaf={}
        for arm in ARMS:
            start=time.perf_counter()
            for _ in range(100):models[arm]['M1'](p)
            leaf[arm]=(time.perf_counter()-start)/100
        leaf['native_core']=models['native']['M1'].core_seconds(p,1000)
        rows.append(dict(root=i,data=data,leaf_seconds=leaf,max_score_error=max_error))
    return rows


def worker():
    raw=sys.stdin.read(1024*1024+1)
    require(len(raw)<=1024*1024,'oversized input')
    msg=json.loads(raw)
    require(set(msg)=={'identity','action','indices','cpu'},'worker request fields')
    require(msg['action'] in ('features','roots'),'worker action')
    require(msg['cpu'] in cfg()['cores']+[cfg()['host_cpu']],'worker CPU')
    require(all(type(i) is int and 0<=i<128 for i in msg['indices']),'worker root IDs')
    os.sched_setaffinity(0,{msg['cpu']})
    path=output()/'protocol/manifest.json'
    require(digest(path.read_bytes())==msg['identity'],'worker identity')
    manifest=check_manifest(path)
    models,portable,cold=load_models(manifest)
    cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')
    data=features(cases,models,portable) if msg['action']=='features' else roots(msg['indices'],cases,models)
    result=dict(schema=SCHEMA,identity=msg['identity'],data=dict(results=data,load_seconds=cold,
                native_identity={k:v.identity for k,v in models['native'].items()},peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(json.dumps(result,allow_nan=False))


def invoke(action,indices,cpu,identity,cancel=None):
    started=time.perf_counter()
    reply=request([sys.executable,'-B','-m','jungle_nnue.engine_native_trial','worker'],
                   dict(identity=identity,action=action,indices=list(indices),cpu=cpu),identity,
                   cfg()['worker_timeout'],cancel)
    manifest=read(output()/'protocol/manifest.json')
    expected={name:dict(abi=ABI,source_sha256=ref['source']['sha256'],artifact_sha256=ref['sha256'],
                        library_sha256=manifest['build']['library_sha256']) for name,ref in manifest['models'].items()}
    require(isinstance(reply,dict) and reply['native_identity']==expected,'native worker identity differs')
    if action=='roots':require({x['root'] for x in reply['results']}==set(indices),'missing worker roots')
    reply['roundtrip_seconds']=time.perf_counter()-started
    return reply


def summarize(rows):
    result={}
    for profile in cfg()['profiles']:
        stats={}
        for arm in ARMS:
            vals=[d for row in rows for d in row['data'] if d['arm']==arm and d['profile']==profile]
            times=sorted(x['elapsed'] for x in vals)
            stats[arm]=dict(count=len(vals),median_ms=1000*median(times),p95_ms=1000*times[int(.95*len(times))],
                           mean_nodes=mean(x['result']['nodes'] for x in vals),
                           depth3_rate=mean(x['result']['completed_depth']>=3 for x in vals),
                           nps=sum(x['result']['nodes'] for x in vals)/sum(times))
        ratios=[]
        for row in rows:
            t={a:[d['elapsed'] for d in row['data'] if d['arm']==a and d['profile']==profile] for a in ARMS}
            ratios.append(median(t['native'])/median(t['lookup']))
        stats['native_lookup_median_ratio']=median(ratios)
        stats['faster_roots']=sum(x<1 for x in ratios)
        stats['p95_ratio']=stats['native']['p95_ms']/stats['lookup']['p95_ms']
        result[profile]=stats
    result['leaf_us']={arm:1e6*median(row['leaf_seconds'][arm] for row in rows) for arm in (*ARMS,'native_core')}
    result['speed_screen']=result['nodes960']['native_lookup_median_ratio']<=.9 and result['nodes960']['p95_ratio']<=1.05
    return result


def run():
    prepare()
    base=output();identity=digest((base/'protocol/manifest.json').read_bytes())
    manifest=check_manifest(base/'protocol/manifest.json')
    if (base/'summary.json').exists():
        (base/'STOP').unlink(missing_ok=True)
        print('performance already completed; use verify',flush=True)
        return
    models,portable,_=load_models(manifest)
    cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')
    os.sched_setaffinity(0,{cfg()['host_cpu']})
    with Session(base,identity,cfg()['seconds']) as lease:
        cancel=lambda:lease.stop.exists() or lease.remaining()<=cfg()['reserve']
        if not (base/'features.json').exists():
            try:record=invoke('features',[],cfg()['host_cpu'],identity,cancel)
            except InterruptedError:
                lease.stop.touch();return
            write(base/'features.json',record)
        else:record=read(base/'features.json')
        require(record['results']['states']==1954,'incomplete feature check')
        lease.pulse(stage='features',states=1954)
        rows=[]
        for group in (range(16),range(16,128)):
            missing=[i for i in group if not (base/f'root-{i:03}.json').exists()]
            with ThreadPoolExecutor(max_workers=len(cfg()['cores'])) as pool:
                jobs={pool.submit(invoke,'roots',missing[j::len(cfg()['cores'])],cpu,identity,cancel):cpu
                      for j,cpu in enumerate(cfg()['cores']) if missing[j::len(cfg()['cores'])]}
                for future in as_completed(jobs):
                    try:
                        reply=future.result()
                    except InterruptedError:
                        lease.stop.touch();return
                    except BaseException as error:
                        lease.stop.touch()
                        write(base/'failure.json',dict(cpu=jobs[future],error=repr(error),identity=identity))
                        raise
                    for row in reply['results']:
                        for d in row['data']:audit(cases['roots'][row['root']]['position'],
                                                  d,cfg()['profiles'][d['profile']],portable['M1'])
                        write(base/f"root-{row['root']:03}.json",dict(identity=identity,check=digest(
                              json.dumps(row,sort_keys=True,allow_nan=False).encode()),**row))
                    write(base/f"worker-{reply['results'][0]['root']:03}.json",
                          {k:v for k,v in reply.items() if k!='results'})
                    lease.pulse(stage='paired',done=len(list(base.glob('root-*.json'))),total=128)
            print('verified roots',len(list(base.glob('root-*.json'))),flush=True)
        for i in range(128):
            row=read(base/f'root-{i:03}.json');require(row['identity']==identity,'root identity')
            check=dict(row);del check['check'];del check['identity']
            require(row['check']==digest(json.dumps(check,sort_keys=True,allow_nan=False).encode()),'root checksum')
            rows.append(row)
        result=dict(identity=identity,features=record['results'],stats=summarize(rows),roots=128)
        write(base/'summary.json',result)
        lease.pulse(stage='complete',roots=128,speed_screen=result['stats']['speed_screen'])
        print(json.dumps(result['stats'],indent=2),flush=True)


def verify():
    base=output();manifest=check_manifest(base/'protocol/manifest.json')
    identity=digest((base/'protocol/manifest.json').read_bytes())
    models,portable,_=load_models(manifest)
    cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')
    saved=read(base/'features.json')['results']
    recomputed=features(cases,models,portable,False)
    for key in ('states','errors','portable_max_error'):require(saved[key]==recomputed[key],'feature audit changed')
    require(len(saved['tactic_records'])==100,'missing tactics')
    for item in saved['tactic_records']:
        equal_fixed(item['reference']['result'],item['native']['result'])
        audit(cases['tactics'][item['index']]['position'],item['native'],{'max_nodes':960},portable[item['model']])
    rows=[]
    for i in range(128):
        row=read(base/f'root-{i:03}.json');require(row['identity']==identity and row['root']==i,'root identity')
        check=dict(row);del check['check'];del check['identity']
        require(row['check']==digest(json.dumps(check,sort_keys=True,allow_nan=False).encode()),'root checksum')
        require(len(row['data'])==len(cfg()['profiles'])*3*cfg()['repeats'],'missing search record')
        for d in row['data']:audit(cases['roots'][i]['position'],d,cfg()['profiles'][d['profile']],portable['M1'])
        for profile in ('nodes960','depth3'):
            for rep in range(cfg()['repeats']):
                group={d['arm']:d['result'] for d in row['data'] if d['profile']==profile and d['rep']==rep}
                equal_fixed(group['reference'],group['native']);equal_fixed(group['reference'],group['lookup'])
        rows.append(row)
    result=dict(identity=identity,features=saved,stats=summarize(rows),roots=128)
    require(result==read(base/'summary.json'),'summary differs')
    print('verified E1b: 1954 states, 100 tactical pairs and 4608 searches')


if __name__=='__main__':
    action=sys.argv[1]
    if action=='worker':worker()
    elif action=='prepare':prepare()
    elif action=='run':run()
    elif action=='verify':verify()
    elif action=='pause':
        output().mkdir(parents=True,exist_ok=True);(output()/'STOP').touch()
        (output()/'screen').mkdir(parents=True,exist_ok=True);(output()/'screen/STOP').touch()
        (output()/'screen/preparation').mkdir(parents=True,exist_ok=True)
        (output()/'screen/preparation/STOP').touch()
    elif action=='status':
        for path in (output()/'status.json',output()/'screen/status.json',output()/'screen/preparation/status.json'):
            if path.exists():
                data=read(path);print(path.parent.name,data['state'],data['progress'],'used',round(data['used']))
        path=output()/'screen/progress.json'
        if path.exists():print(read(path))
    else:raise SystemExit('prepare | run | verify | status | pause | worker')
