"""Read-only re-audit of saved remaining-engine trials; no searches or matches."""
import json,subprocess
from pathlib import Path
from statistics import median
import numpy as np
from .engine_all_screen import ROOT,CASES,INDICES,ref,write
from . import playground_simd as assets
from .engine.rules import Position
from .engine.context import observation
from .engine.benchmark import signature
from .engine_precision_native import Hybrid,audit as precision_audit
from .engine.native_tt_hash import audit_tt_hash

def check_ref(r,revision):
    actual=assets.digest((ROOT/r['path']).read_bytes())
    if actual!=r['sha256']:
        actual=assets.digest(subprocess.check_output(['git','show',revision+':'+r['path']],cwd=ROOT))
    if actual!=r['sha256']:raise ValueError('frozen source/input changed: '+r['path'])
def walk(value,revision):
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:check_ref(value,revision)
        for item in value.values():walk(item,revision)
    elif isinstance(value,list):
        for item in value:walk(item,revision)
def verify(stage,export=False):
    out=ROOT/f'artifacts/runs/engine-search/all-{stage}';meta=assets.read(out/'manifest.json');summary=assets.read(out/'summary.json');walk(meta,meta['revision']);walk(summary.get('evidence',[]),meta['revision'])
    rows=[assets.read(p) for p in sorted(out.glob('record-*.json'))];cases=assets.read(CASES)['roots'];portable={};models={}
    for name in ('H0','M1'):
        source=meta['models'][name]['source'] if stage not in ('time-v1','precision-v1') else None
        if source:
            portable[name]=assets.portable_model(str(ROOT),source['path'],source['sha256']);doc=assets.read(ROOT/source['path']);models[name]={m:Hybrid(doc,m) for m in (32,8,16)}
    if stage=='precision-native-v1':
        numerical=assets.read(out/'numerical.json')
        if len(numerical)!=256 or len(rows)!=48:raise ValueError('precision schedule incomplete')
        for row in numerical:
            pos=Position.from_dict(cases[row['index']]['position']);record=observation(pos);n=row['model']
            if max(abs(a-b) for a,b in zip(row['native']['0'],portable[n].predict(record)))>1e-11:raise ValueError('precision F64 reference')
            for m in (32,8,16):
                if max(abs(a-b) for a,b in zip(row['reference'][str(m)],models[n][m].predict(record)))>1e-12:raise ValueError('precision numerical reference')
        for row in rows:
            for m in (32,8,16):
                d=row['decisions'][str(m)]
                try:precision_audit(cases[row['index']]['position'],d['result'],d['limits'],models[row['model']][m],d['elapsed'],2e-6 if m==32 else 1e-10)
                except ValueError as exc:
                    if d.get('audit_error')!=str(exc):raise
                else:
                    if d.get('audit_error'):raise ValueError('unreproducible audit error')
        for n in ('H0','M1'):
            fixed=[r for r in rows if r['model']==n and r['kind']=='fixed'];nums=[r for r in numerical if r['model']==n]
            for m in ('32','8','16'):
                r=summary['results'][n][m];gain=1-sum(x['decisions'][m]['elapsed'] for x in fixed)/sum(x['decisions']['0']['elapsed'] for x in fixed)
                drift=max(max(abs(a-b) for a,b in zip(x['native'][m],x['native']['0'])) for x in nums)
                if gain!=r['time_reduction'] or drift!=r['max_probability_error']:raise ValueError('precision aggregation')
    elif stage=='time-native-v1':
        if len(rows)!=64:raise ValueError('scheduler schedule incomplete')
        for row in rows:
            for key,d in row['decisions'].items():
                r=d['result'];normal=dict(r);identity={k:v for k,v in d['native_identity'].items() if k!='time_predict_abi'};limits=dict(max_depth=64,max_nodes=2000000,tt_capacity=50000,time_limit=row['ms']/1000)
                if r['stop_reason']=='time_managed':
                    it=r['iterations']
                    if len(it)<3 or it[-1]['move']!=it[-2]['move'] or it[-1]['seconds']*meta['growth']<=meta['guard']*max(0,limits['time_limit']-it[-1]['cumulative_seconds']):raise ValueError('saved scheduler predicate')
                    normal['stop_reason']='max_depth';limits['max_depth']=r['completed_depth']
                audit_tt_hash(cases[row['index']]['position'],dict(d,result=normal,native_identity=identity),limits,portable[row['model']],identity,512-len(assets.frozen_binding(ROOT)['unsafe_columns'][row['model']]))
        for n in ('H0','M1'):
            g=[r for r in rows if r['model']==n];lost=sum(r['decisions']['candidate']['result']['completed_depth']<r['decisions']['base']['result']['completed_depth'] for r in g);gain=1-sum(r['decisions']['candidate']['elapsed'] for r in g)/sum(r['decisions']['base']['elapsed'] for r in g)
            if lost!=summary['results'][n]['lost_completed_searches'] or gain!=summary['results'][n]['time_reduction']:raise ValueError('scheduler aggregation')
    elif stage=='profile-v1':
        if len(rows)!=48:raise ValueError('profile schedule incomplete')
        for r in rows:
            s=signature(r['result'])
            if s['stop_reason']=='time_budget':s['stop_reason']='node_budget'
            if s!=r['checked'] or min(r['parts'].values())<0 or sum(r['parts'].values())>r['shadow']:raise ValueError('saved profile tree/timings')
        for n in ('H0','M1'):
            g=[r for r in rows if r['model']==n];parts={k:sum(r['parts'][k] for r in g)/sum(r['shadow'] for r in g) for k in g[0]['parts']}
            if parts!=summary['results'][n]['parts_fraction']:raise ValueError('profile aggregation')
    elif stage=='parallel-v2':
        if len(rows)!=32:raise ValueError('parallel schedule incomplete')
        for row in rows:
            n=row['model'];protocol=assets.frozen_binding(ROOT,assets.VECTOR,n);identity=assets.expected_identity(dict(protocol,library=meta['parent']),'avx2',n)
            from .engine.native_tt_hash import HASH_ABI
            identity['tt_hash_abi']=HASH_ABI
            for d in row['children']:
                if len(d['affinity'])!=1 or d['affinity'][0] not in meta['cores']:raise ValueError('parallel core binding')
                if d['result']['completed_depth']:audit_tt_hash(d['child_state'],dict(result=d['result'],elapsed=d['wall'],native_identity=identity),dict(max_depth=5,max_nodes=2000000,tt_capacity=50000),portable[n],identity,512-len(protocol['unsafe_columns'][n]))
            if max(d['value'] for d in row['children'])!=row['serial']['value']:raise ValueError('parallel minimax')
        for n in ('H0','M1'):
            g=[r for r in rows if r['model']==n];gain=1-sum(r['parallel_wall'] for r in g)/sum(r['serial_wall'] for r in g)
            if gain!=summary['results'][n]['warm_time_reduction']:raise ValueError('parallel aggregation')
    elif stage in ('time-v1','precision-v1'):
        # The typed/offline preparation reports are ancillary; native trials decide adoption.
        if stage=='precision-v1':
            if len(assets.read(out/'rows.json'))!=256:raise ValueError('typed schedule incomplete')
        else:
            from .engine_time_trial import load,TRAIN,TEST
            inputs=[p for folder in ('v2-tt-save-v1','v2-tt-priority-v1') for p in (ROOT/'artifacts/runs/engine-search'/folder).glob('record-*.json')]
            write(out/'inputs.json',[ref(p) for p in sorted(inputs)])
    else:raise ValueError('unknown verification stage')
    inventory=[ref(p) for p in sorted(out.glob('record-*.json'))]
    for name in ('numerical.json','rows.json','inputs.json'):
        if (out/name).exists():inventory.append(ref(out/name))
    write(out/'records-manifest.json',inventory)
    result=dict(summary,verification=dict(records=len(rows),records_manifest=ref(out/'records-manifest.json'),source_revision=meta['revision']),evidence=[ref(out/'manifest.json'),ref(out/'summary.json')])
    if export:write(ROOT/f'docs/experiments/engine-search-v1/all-{stage}-summary.json',result)
    print('verified',stage,len(rows),'saved searches; no reruns')
if __name__=='__main__':
    import sys
    for stage in ('time-v1','precision-v1','precision-native-v1','time-native-v1','profile-v1','parallel-v2'):verify(stage,'--export' in sys.argv)
