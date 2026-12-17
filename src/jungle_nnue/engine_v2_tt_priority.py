"""V2-3C2 depth-priority screen: frozen comparison, repeated timing, saved PV verification."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

from . import playground_simd as assets
from .engine.native_simd import audit_simd_native
from .engine.native_tt_hash import HASH_ABI, NativeTTHashSearcher, build, audit_tt_hash
from .engine.native_tt_priority import PRIORITY_ABI, NativePrioritySearcher, audit_priority
from .engine.profiles import VECTOR, digest
from .engine.rules import Position
from .engine_v2_profile import ROOT, CASES

OUT = ROOT/'artifacts/runs/engine-search/v2-tt-priority-v1'
TIMED_INDICES = (0,9,32,41,64,73,96,105)
INDICES = TIMED_INDICES
SECONDS = 360


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def ref(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=assets.digest(path.read_bytes()))


def signature(result):
    data = json.loads(json.dumps(result, allow_nan=False))
    del data['seconds']
    for row in data['iterations']:
        del row['seconds'], row['cumulative_seconds']
    return digest(data)


def values(result):
    return result['completed_depth'],result['stop_reason'],[(r['depth'],r['value']) for r in result['iterations']],result['value']


def summary(records):
    out={}
    for name in ('H0','M1'):
        group=[r for r in records if r['kind']=='performance' and r['model']==name]
        times={a:sum(r[a]['elapsed'] for r in group) for a in ('base','hash')}
        nodes={a:sum(r[a]['result']['nodes'] for r in group) for a in ('base','hash')}
        full=[i for i in INDICES if all(r[a]['result']['completed_depth']==7 for r in group if r['index']==i for a in ('base','hash'))]
        root_gain=median(1-median(r['hash']['elapsed'] for r in group if r['index']==i)/median(r['base']['elapsed'] for r in group if r['index']==i) for i in full)
        gain=1-times['hash']/times['base']
        active=sum(r['hash']['policy_stats']['evicted']+r['hash']['policy_stats']['rejected']>0 for r in group)
        timed={}
        for ms in (350,1000):
            batch=[r for r in records if r['kind']=='timed' and r['model']==name and r['ms']==ms]
            timed[str(ms)]={a:dict(count=len(batch),nps=sum(r[a]['result']['nodes'] for r in batch)/sum(r[a]['elapsed'] for r in batch),
                depth_median=median(r[a]['result']['completed_depth'] for r in batch),max_seconds=max(r[a]['elapsed'] for r in batch),
                active=sum(r[a].get('policy_stats',{}).get('evicted',0)+r[a].get('policy_stats',{}).get('rejected',0)>0 for r in batch)) for a in ('base','hash')}
        out[name]=dict(performance_pairs=len(group),seconds=times,nodes=nodes,node_reduction=1-nodes['hash']/nodes['base'],time_reduction=gain,
            full_roots=len(full),median_full_root_reduction=root_gain,active_performance_pairs=active,
            engineering_gate=gain>=.05 and root_gain>0 and active>0,timed=timed,
            policy_totals={k:sum(r['hash']['policy_stats'][k] for r in group) for k in ('admitted','rejected','evicted')})
    return out


def start():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):
        raise ValueError('freeze V2-3C2 code before running')
    protocol = assets.frozen_binding(ROOT,VECTOR,'H0')
    assets.frozen_binding(ROOT,VECTOR,'M1')
    os.sched_setaffinity(0,{22})
    OUT.mkdir(parents=True,exist_ok=False)
    begin=perf_counter()
    parent=ROOT/'artifacts/runs/engine-search/v2-tt-hash-v1/hash/libjungle_simd_tt_hash_f64.so'
    parent_sha='7fee5291ca3652b5181be839b795ea1b51b778aa1ae018dc6218961559b2de19'
    if assets.digest(parent.read_bytes())!=parent_sha:raise ValueError('frozen hash parent changed')
    protocol=dict(protocol,library=ref(parent))
    a,base_build=build(ROOT,OUT/'base')
    b,hash_build=build(ROOT,OUT/'hash',priority=True)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    experiment=dict(revision=revision,cpu=22,seconds=SECONDS,source=ref(Path(__file__)),
        cases=ref(CASES),protocol=ref(ROOT/assets.PROTOCOL_PATH),frozen=protocol['library'],
        models=protocol['models'],unsafe_columns=protocol['unsafe_columns'],
        libraries=dict(base=ref(a),hash=ref(b)),builds=dict(base=base_build,hash=hash_build),
        screen_nodes=[768,8192],performance_depth=7,repeats=2,indices=INDICES,
        timed_indices=TIMED_INDICES,times_ms=[350,1000],minimum_reduction=.05)
    write(OUT/'protocol.json',experiment)
    identity=assets.digest((OUT/'protocol.json').read_bytes())
    cases=assets.read(CASES)['roots']; records=[]
    def save(row):
        row['identity']=identity;row['check']=digest(row)
        write(OUT/f'record-{len(records):04}.json',row);records.append(row)
    def budget():
        if perf_counter()-begin>SECONDS-10:raise TimeoutError('V2-3C2 budget exceeded; records retained')
    with ExitStack() as stack:
        engines={};portable={}
        for name in ('H0','M1'):
            source=protocol['models'][name]['source']
            portable[name]=assets.portable_model(str(ROOT),source['path'],source['sha256'])
            engines[name]={}
            for arm in ('frozen','base','hash'):
                conf=protocol if arm=='frozen' else dict(protocol,library=experiment['libraries'][arm])
                model=assets.evaluator(ROOT,conf,name);stack.callback(model.close)
                engine=NativePrioritySearcher(model) if arm=='hash' else NativeTTHashSearcher(model)
                expected=assets.expected_identity(conf,'avx2',name)
                expected['tt_hash_abi']=HASH_ABI
                if arm=='hash':expected['tt_priority_abi']=PRIORITY_ABI
                if engine.identity!=expected:raise ValueError('V2-3C2 identity differs')
                engines[name][arm]=engine
                engine.search(Position.from_dict(cases[0]['position']),max_depth=3)
        def search(name,arm,p,limits):
            engine=engines[name][arm];start_time=perf_counter()
            result=engine.search(p,**limits).to_dict()
            decision=dict(result=result,elapsed=perf_counter()-start_time,native_identity=engine.identity)
            if arm=='hash':decision['policy_stats']=engine.policy_stats()
            return decision
        for i,case in enumerate(cases):
            p=Position.from_dict(case['position'])
            for name in ('H0','M1'):
                for nodes in experiment['screen_nodes']:
                    budget();row=dict(kind='screen',model=name,index=i,nodes=nodes)
                    for arm in ('frozen','base','hash'):row[arm]=search(name,arm,p,dict(max_nodes=nodes))
                    if len({signature(row[arm]['result']) for arm in ('frozen','base','hash')})!=1:
                        raise ValueError('V2-3C2 screen differs')
                    save(row)
            if i%32==31:print('screen',i+1,flush=True)
        for j,i in enumerate(INDICES):
            p=Position.from_dict(cases[i]['position'])
            for name in ('H0','M1'):
                budget();reference=search(name,'frozen',p,dict(max_depth=7,max_nodes=2000000))
                for rep in range(2):
                    row=dict(kind='performance',model=name,index=i,rep=rep,depth=7,frozen=reference)
                    for arm in ('base','hash')[::(-1 if (j+rep)%2 else 1)]:
                        row[arm]=search(name,arm,p,dict(max_depth=7,max_nodes=2000000))
                    if signature(row['base']['result'])!=signature(row['frozen']['result']) or values(row['base']['result'])!=values(row['hash']['result']):
                        raise ValueError('V2-3C2 fixed-depth score differs')
                    if any(row[a]['result']['stop_reason']=='node_budget' for a in ('base','hash')):
                        raise ValueError('incomplete fixed-depth search')
                    for a in ('base','hash'):
                        auditor=audit_priority if a=='hash' else audit_tt_hash
                        auditor(p.to_dict(),row[a],dict(max_depth=7,max_nodes=2000000),portable[name],row[a]['native_identity'],512-len(protocol['unsafe_columns'][name]))
                    save(row)
            print('performance',i,flush=True)
        for j,i in enumerate(TIMED_INDICES):
            p=Position.from_dict(cases[i]['position'])
            for name in ('H0','M1')[::(-1 if j%2 else 1)]:
                for ms in (350,1000)[::(-1 if j%2 else 1)]:
                    order=('base','hash') if j%2 else ('hash','base')
                    for rep,pair_order in enumerate((order,order[::-1])):
                        budget();row=dict(kind='timed',model=name,index=i,ms=ms,rep=rep)
                        limits=dict(max_depth=64,max_nodes=2000000,time_limit=ms/1000)
                        for arm in pair_order:
                            decision=search(name,arm,p,limits)
                            auditor=audit_priority if arm=='hash' else audit_tt_hash
                            auditor(p.to_dict(),decision,limits,portable[name],decision['native_identity'],
                                    512-len(protocol['unsafe_columns'][name]))
                            row[arm]=decision
                        save(row)
            print('timed',i,flush=True)
    write(OUT/'summary.json',dict(revision=revision,protocol_sha256=identity,records=len(records),
        used_seconds=perf_counter()-begin,results=summary(records),
        decision='retain_experimental' if all(v['engineering_gate'] for v in summary(records).values()) else 'do_not_adopt',
        interpretation='Depth-priority experiment; fixed-depth scores matched, nodes and PV may change; timed searches are independently audited, no strength claim.'))


def verify():
    experiment=assets.read(OUT/'protocol.json');identity=assets.digest((OUT/'protocol.json').read_bytes())
    refs=[experiment[k] for k in ('source','cases','protocol','frozen')]+list(experiment['libraries'].values())
    refs += [m[k] for m in experiment['models'].values() for k in ('source','artifact')]
    refs += [dict(path=p,sha256=sha) for build in experiment['builds'].values() for p,sha in build['sources'].items()]
    for item in refs:
        if assets.digest((ROOT/item['path']).read_bytes())!=item['sha256']:raise ValueError('V2-3C2 evidence changed')
    cases=assets.read(CASES)['roots'];protocol=assets.read(ROOT/assets.PROTOCOL_PATH)
    protocol=dict(protocol,library=experiment['frozen'])
    records=[];schedule=set()
    for path in sorted(OUT.glob('record-*.json')):
        row=assets.read(path);checksum=row.pop('check')
        if row['identity']!=identity or digest(row)!=checksum:raise ValueError('V2-3C2 record changed')
        name=row['model'];key=(row['kind'],name,row['index'],row.get('nodes',row.get('depth',row.get('ms'))),row.get('rep',0))
        if key in schedule:raise ValueError('duplicate V2-3C2 condition')
        schedule.add(key)
        for arm in ('frozen','base','hash') if row['kind']!='timed' else ('base','hash'):
            config=protocol if arm=='frozen' else dict(protocol,library=experiment['libraries'][arm])
            expected=assets.expected_identity(config,'avx2',name)
            expected['tt_hash_abi']=HASH_ABI
            if arm=='hash':expected['tt_priority_abi']=PRIORITY_ABI
            if row[arm]['native_identity']!=expected:raise ValueError('V2-3C2 saved identity differs')
        if row['kind']=='screen':
            if len({signature(row[arm]['result']) for arm in ('frozen','base','hash')})!=1:
                raise ValueError('saved V2-3C2 screen differs')
        elif row['kind']=='performance':
            if signature(row['base']['result'])!=signature(row['frozen']['result']) or values(row['base']['result'])!=values(row['hash']['result']):
                raise ValueError('saved V2-3C2 scores differ')
            source=experiment['models'][name]['source'];portable=assets.portable_model(str(ROOT),source['path'],source['sha256'])
            for arm in ('base','hash'):
                auditor=audit_priority if arm=='hash' else audit_tt_hash
                auditor(cases[row['index']]['position'],row[arm],dict(max_depth=7,max_nodes=2000000),portable,row[arm]['native_identity'],512-len(experiment['unsafe_columns'][name]))
        else:
            source=experiment['models'][name]['source']
            portable=assets.portable_model(str(ROOT),source['path'],source['sha256'])
            limits=dict(max_depth=64,max_nodes=2000000,time_limit=row['ms']/1000)
            for arm in ('base','hash'):
                auditor=audit_priority if arm=='hash' else audit_tt_hash
                auditor(cases[row['index']]['position'],row[arm],limits,portable,
                        row[arm]['native_identity'],512-len(experiment['unsafe_columns'][name]))
        records.append(row)
    expected={('screen',n,i,b,0) for n in ('H0','M1') for i in range(len(cases)) for b in (768,8192)}
    expected|={('performance',n,i,7,r) for n in ('H0','M1') for i in INDICES for r in range(2)}
    expected|={('timed',n,i,ms,r) for n in ('H0','M1') for i in TIMED_INDICES for ms in (350,1000) for r in range(2)}
    result=assets.read(OUT/'summary.json')
    if (schedule!=expected or result['results']!=summary(records) or result['records']!=len(records)
            or result['protocol_sha256']!=identity or result['used_seconds']>SECONDS):
        raise ValueError('V2-3C2 schedule or summary mismatch')
    print('verified V2-3C2:',len(records),'records; full trees and timed PV passed')
    return result


if __name__=='__main__':
    command=sys.argv[1] if len(sys.argv)>1 else 'start'
    if command=='start':start()
    elif command=='verify':verify()
    elif command=='export':
        result=verify();result['evidence']=[ref(OUT/'protocol.json'),ref(OUT/'summary.json')]
        write(ROOT/'docs/experiments/engine-search-v1/v2-tt-priority-summary.json',result)
    else:raise SystemExit('start | verify | export')
