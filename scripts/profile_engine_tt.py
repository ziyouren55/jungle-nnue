"""Bounded TT diagnostic on frozen E3a, with exact non-time equivalence checks."""
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from jungle_nnue.engine.native_history import NativeHistorySearcher
from jungle_nnue.engine.native_terra import NativeEvaluator,FLAGS,digest
from jungle_nnue.engine.rules import Position

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/runs/engine-search/e3b-profile-v1'
KEYS=('hash_calls','hash_ns','key_calls','key_ns','probe_calls','probe_ns',
      'store_calls','store_ns','hint_calls','hint_ns','key_bytes')


class Stats(ct.Structure):
    _fields_=[(key,ct.c_int64) for key in KEYS]


def read(path): return json.loads(path.read_text())
def bound(path): return dict(path=str(path.relative_to(ROOT)),sha256=digest(path.read_bytes()))


def comparable(result):
    r=result.to_dict(); r.pop('seconds')
    r['iterations']=[{k:v for k,v in it.items() if k not in ('seconds','cumulative_seconds')} for it in r['iterations']]
    return r


def statistics(records,profiles):
    result={}
    for name in profiles:
        data=[r for r in records if r['profile']==name and r['arm']=='profiled']
        total={key:sum(r['tt_profile'][key] for r in data) for key in KEYS if key!='key_bytes'}
        seconds=sum(r['result']['seconds'] for r in data)
        regions=total['probe_ns']+total['store_ns']+total['hint_ns']
        result[name]=dict(searches=len(data),totals=total,key_bytes=data[0]['tt_profile']['key_bytes'],
                          instrumented_tt_fraction=regions/(seconds*1e9),
                          profiled_seconds=seconds,outer_minus_internal_ms=1000*sum(r['elapsed']-r['result']['seconds'] for r in data)/len(data))
    return result


def run():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT).strip():raise ValueError('TT profile requires clean worktree')
    if BASE.exists():raise ValueError('TT profile already exists; use verify')
    start=time.monotonic(); BASE.mkdir(parents=True); os.sched_setaffinity(0,{22})
    parent_path=ROOT/'artifacts/runs/engine-search/e3a-v1/protocol.json'; parent=read(parent_path)
    cases_path=ROOT/'artifacts/runs/engine-search/e0-v1/cases.json'; cases=read(cases_path)
    sources=('engine/native/terra_f64.cpp','engine/native/terra_acc_f64.cpp','engine/native/terra_acc_f64.h',
             'engine/native/search_f64.cpp','engine/native/search_tt_profile_f64.h','engine/native/search_tt_profile_acc_f64.cpp',
             'scripts/profile_engine_tt.py','docs/experiments/engine-search-v1/e3b-profile.md')
    library=BASE/'libjungle_tt_profile_f64.so'
    subprocess.run(['c++',*FLAGS,str(ROOT/'engine/native/terra_acc_f64.cpp'),
                    str(ROOT/'engine/native/search_tt_profile_acc_f64.cpp'),'-o',str(library)],
                   check=True,capture_output=True,timeout=60)
    ref=parent['models']['M1']; models=[]
    for lib in (ROOT/parent['library']['path'],library):
        models.append(NativeEvaluator(ROOT/ref['artifact']['path'],lib,ref['source']['sha256'],ref['artifact']['sha256']))
    old,profiled=[NativeHistorySearcher(model) for model in models]
    lib=models[1].lib; lib.jungle_search_tt_profile_abi.restype=ct.c_char_p; lib.jungle_search_tt_profile_size.restype=ct.c_size_t
    if lib.jungle_search_tt_profile_abi().decode()!='jungle-tt-profile-ns-v1' or lib.jungle_search_tt_profile_size()!=ct.sizeof(Stats):
        raise ValueError('TT profile ABI differs')
    lib.jungle_search_tt_profile_last.argtypes=[ct.POINTER(Stats)]; lib.jungle_search_tt_profile_last.restype=ct.c_int
    protocol=dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  sources=[bound(ROOT/p) for p in sources],cases=bound(cases_path),parent=bound(parent_path),
                  baseline_library=parent['library'],model=ref,library=bound(library),flags=list(FLAGS),
                  cpu=22,seconds=180,repeats=3,profiles=dict(nodes960=dict(max_nodes=960),depth3=dict(max_depth=3)))
    (BASE/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n'); identity=digest((BASE/'protocol.json').read_bytes())
    all_records=[]
    for index,row in enumerate(cases['roots']):
        p=Position.from_dict(row['position']); records=[]
        for rep in range(3):
            for name,limits in protocol['profiles'].items():
                if time.monotonic()-start>=180:raise TimeoutError('TT profile budget exceeded')
                group={}
                for arm in ('old','profiled')[::(-1 if (index+rep)%2 else 1)]:
                    searcher=old if arm=='old' else profiled; begin=time.perf_counter(); result=searcher.search(p,**limits)
                    elapsed=time.perf_counter()-begin; item=dict(root=index,rep=rep,profile=name,arm=arm,result=result.to_dict(),elapsed=elapsed)
                    if arm=='profiled':
                        stats=Stats()
                        if lib.jungle_search_tt_profile_last(ct.byref(stats)):raise ValueError('TT profile missing')
                        item['tt_profile']={key:getattr(stats,key) for key in KEYS}
                        if stats.probe_calls!=result.tt_probes:raise ValueError('TT probe accounting differs')
                    group[arm]=comparable(result); records.append(item)
                if group['old']!=group['profiled']:raise ValueError('profiling changed non-time search results')
        body=dict(root=index,records=records); payload=dict(identity=identity,check=sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest(),**body)
        (BASE/f'root-{index:03}.json').write_text(json.dumps(payload,indent=2)+'\n'); all_records.extend(records)
        if (index+1)%16==0:print('TT profile roots',index+1,flush=True)
    summary=dict(used_seconds=time.monotonic()-start,statistics=statistics(all_records,protocol['profiles']),records=len(all_records),protocol_sha256=identity,
                 interpretation='Timers perturb execution; nested hash/key times are subsets, not additive overhead or a speedup result.')
    (BASE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary),flush=True)


def verify():
    p=read(BASE/'protocol.json'); identity=digest((BASE/'protocol.json').read_bytes())
    refs=p['sources']+[p['cases'],p['parent'],p['baseline_library'],p['library'],p['model']['source'],p['model']['artifact']]
    if any(digest((ROOT/r['path']).read_bytes())!=r['sha256'] for r in refs):raise ValueError('TT profile source changed')
    all_records=[]
    for index in range(128):
        r=read(BASE/f'root-{index:03}.json'); body={k:v for k,v in r.items() if k not in ('identity','check')}
        if r['root']!=index or r['identity']!=identity or r['check']!=sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest():raise ValueError('TT profile record differs')
        if len(r['records'])!=12:raise ValueError('TT profile coverage differs')
        for rep in range(3):
            for name in p['profiles']:
                pair=[d for d in r['records'] if d['rep']==rep and d['profile']==name]
                if len(pair)!=2 or {d['arm'] for d in pair}!={'old','profiled'}:raise ValueError('TT profile pair differs')
                values=[]
                for d in pair:
                    if d['root']!=index:raise ValueError('TT profile root differs')
                    if d['arm']=='profiled':
                        s=d['tt_profile']
                        if set(s)!=set(KEYS) or any(v<0 for v in s.values()) or s['probe_calls']!=d['result']['tt_probes']:
                            raise ValueError('TT profile counters differ')
                    v=dict(d['result']); v.pop('seconds'); v['iterations']=[{k:x for k,x in it.items() if k not in ('seconds','cumulative_seconds')} for it in v['iterations']]; values.append(v)
                if values[0]!=values[1]:raise ValueError('TT profile equivalence differs')
        all_records.extend(r['records'])
    summary=read(BASE/'summary.json')
    if (summary['records']!=len(all_records) or summary['protocol_sha256']!=identity
        or summary['used_seconds']>p['seconds'] or summary['statistics']!=statistics(all_records,p['profiles'])):
        raise ValueError('TT profile summary differs')
    print('verified TT profile:',len(all_records),'searches; all aggregates rebuilt')


if __name__=='__main__':
    verify() if len(sys.argv)>1 and sys.argv[1]=='verify' else run()
