"""E5 shadow eligibility only; no reduced search and no estimated speedup."""
from collections import Counter
import ctypes as ct
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from jungle_nnue.engine.native_direct_den import NativeDenSearcher
from jungle_nnue.engine.native_terra import NativeEvaluator, FLAGS, digest
from jungle_nnue.engine.rules import Position

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/runs/engine-search/e5-profile-v1'
ABI='jungle-search-lmr-shadow-f64-v1'
PROFILE_ABI='jungle-lmr-shadow-counts-v1'
KEYS=('examined','eligible','completed','subtree_nodes','outermost_nodes','alpha_improvements','beta_cutoffs','best_changes')
SOURCES=('engine/native/terra_f64.cpp','engine/native/terra_acc_f64.cpp','engine/native/terra_acc_f64.h',
         'engine/native/search_f64.cpp','engine/native/search_direct_den_f64.h','engine/native/search_history_f64.h',
         'engine/native/search_lmr_profile_acc_f64.cpp','engine/native/search_lmr_profile_f64.h',
         'scripts/profile_engine_lmr.py','src/jungle_nnue/engine/native_direct_den.py',
         'src/jungle_nnue/engine/native_history.py','src/jungle_nnue/engine/native_accumulator.py',
         'src/jungle_nnue/engine/native_search.py','src/jungle_nnue/engine/native_terra.py',
         'docs/experiments/engine-search-v1/e5-profile.md')

class Counts(ct.Structure):
    _fields_=[(k,ct.c_int64) for k in KEYS]
class Stats(ct.Structure):
    _fields_=[('by_depth',Counts*65)]

class NativeLmrProfile(NativeDenSearcher):
    abi=ABI
    def __init__(self,evaluator):
        super().__init__(evaluator)
        self.lib.jungle_search_lmr_profile_abi.restype=ct.c_char_p
        self.lib.jungle_search_lmr_profile_size.restype=ct.c_size_t
        if self.lib.jungle_search_lmr_profile_abi().decode()!=PROFILE_ABI or self.lib.jungle_search_lmr_profile_size()!=ct.sizeof(Stats):
            raise ValueError('LMR profile ABI differs')
        self.lib.jungle_search_lmr_profile_last.argtypes=[ct.POINTER(Stats)]
        self.lib.jungle_search_lmr_profile_last.restype=ct.c_int
        self.identity.update(lmr_profile_abi=PROFILE_ABI)
    def profile(self,result):
        out=Stats()
        if self.lib.jungle_search_lmr_profile_last(ct.byref(out)):raise ValueError('missing LMR profile')
        rows=[{k:getattr(c,k) for k in KEYS} for c in out.by_depth]
        validate(rows,result.to_dict()); return rows

def validate(rows,result):
    if len(rows)!=65:raise ValueError('LMR depth coverage')
    for depth,c in enumerate(rows):
        if set(c)!=set(KEYS) or any(type(v) is not int or v<0 for v in c.values()):raise ValueError('LMR counter types')
        if not (c['completed']<=c['eligible']<=c['examined'] and c['outermost_nodes']<=c['subtree_nodes']
                and max(c['alpha_improvements'],c['beta_cutoffs'],c['best_changes'])<=c['completed']
                and c['beta_cutoffs']<=c['alpha_improvements']<=c['best_changes']):raise ValueError('LMR counter bounds')
        if depth<3 and any(c[k] for k in KEYS if k!='examined'):raise ValueError('LMR shallow eligibility')
    if sum(c['outermost_nodes'] for c in rows)>result['nodes']:raise ValueError('LMR overlapping outer scopes')
    if sum(c['examined'] for c in rows)>result['nodes']:raise ValueError('LMR examined moves')
    if sum(c['beta_cutoffs'] for c in rows)>result['beta_cutoffs']:raise ValueError('LMR cutoff accounting')

def build(root,output):
    root,output=Path(root),Path(output); output.mkdir(parents=True,exist_ok=True)
    lib=output/'libjungle_lmr_profile_f64.so'
    subprocess.run(['c++',*FLAGS,str(root/'engine/native/terra_acc_f64.cpp'),str(root/'engine/native/search_lmr_profile_acc_f64.cpp'),'-o',str(lib)],check=True,capture_output=True,timeout=60)
    return lib

def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def bound(path):return dict(path=str(path.relative_to(ROOT)),sha256=digest(path.read_bytes()))
def comparable(value):
    r=deepcopy(value); r.pop('seconds')
    r['iterations']=[{k:v for k,v in row.items() if k not in ('seconds','cumulative_seconds')} for row in r['iterations']]
    return r

def statistics(records,profiles):
    out={}
    for name in profiles:
        selected=[r for r in records if r['profile']==name and r['arm']=='profiled']
        rows=[{k:sum(r['lmr_profile'][d][k] for r in selected) for k in KEYS} for d in range(65)]
        totals={k:sum(r[k] for r in rows) for k in KEYS}; nodes=sum(r['result']['nodes'] for r in selected)
        out[name]=dict(searches=len(selected),by_depth=rows,totals=totals,nodes=nodes,
                       outermost_node_fraction=totals['outermost_nodes']/nodes if nodes else 0.,
                       completed_depths=dict(Counter(str(r['result']['completed_depth']) for r in selected)),
                       stop_reasons=dict(Counter(r['result']['stop_reason'] for r in selected)))
    return out

def save_root(index,records,identity):
    body=dict(root=index,records=records)
    write(BASE/f'root-{index:03}.json',dict(identity=identity,check=digest(json.dumps(body,sort_keys=True,allow_nan=False).encode()),**body))

def run():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT).strip():raise ValueError('LMR profile requires clean worktree')
    if BASE.exists():raise ValueError('LMR profile already exists; use verify')
    start=time.monotonic(); BASE.mkdir(parents=True); os.sched_setaffinity(0,{22})
    parent_path=ROOT/'artifacts/runs/engine-search/e4a-v1/protocol.json'; parent=read(parent_path)
    cases_path=ROOT/'artifacts/runs/engine-search/e0-v1/cases.json'; cases=read(cases_path)
    library=build(ROOT,BASE/'build'); ref=parent['models']['M1']
    protocol=dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  sources=[bound(ROOT/p) for p in SOURCES],cases=bound(cases_path),parent=bound(parent_path),
                  baseline_library=parent['library'],model=ref,library=bound(library),flags=list(FLAGS),
                  compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
                  cpu=22,seconds=1800,repeats=3,profiles=dict(nodes960=dict(max_nodes=960),depth5=dict(max_depth=5)))
    write(BASE/'protocol.json',protocol); identity=digest((BASE/'protocol.json').read_bytes())
    models=[NativeEvaluator(ROOT/ref['artifact']['path'],lib,ref['source']['sha256'],ref['artifact']['sha256']) for lib in (ROOT/parent['library']['path'],library)]
    old,profiled=NativeDenSearcher(models[0]),NativeLmrProfile(models[1]); all_records=[]; state='completed'
    try:
        for index,row in enumerate(cases['roots']):
            p=Position.from_dict(row['position']); records=[]
            for rep in range(3):
                for name,limits in protocol['profiles'].items():
                    pair=[]
                    for arm in ('old','profiled')[::(-1 if (index+rep)%2 else 1)]:
                        remaining=1800-(time.monotonic()-start)
                        if remaining<=1:raise TimeoutError('LMR profile cumulative budget')
                        searcher=old if arm=='old' else profiled; begin=time.perf_counter()
                        result=searcher.search(p,**limits,time_limit=remaining-0.5)
                        item=dict(root=index,rep=rep,profile=name,arm=arm,result=result.to_dict(),elapsed=time.perf_counter()-begin,
                                  identity=searcher.identity,cpu=sorted(os.sched_getaffinity(0)))
                        if arm=='profiled':item['lmr_profile']=profiled.profile(result)
                        records.append(item); all_records.append(item); save_root(index,records,identity)
                        if result.stop_reason=='time_budget':raise TimeoutError('LMR profile cumulative budget')
                        pair.append(comparable(result.to_dict()))
                    if pair[0]!=pair[1]:raise ValueError('LMR profiling changed non-time results')
            if (index+1)%16==0:print('LMR profile roots',index+1,flush=True)
    except TimeoutError:
        state='incomplete'
    summary=dict(status=state,used_seconds=time.monotonic()-start,records=len(all_records),protocol_sha256=identity,
                 statistics=statistics(all_records,protocol['profiles']),
                 interpretation='Shadow coverage only. Nested subtree counts overlap; outermost coverage is not saved work or speedup. Incomplete runs support no adoption conclusion.')
    write(BASE/'summary.json',summary); print(state,len(all_records),'searches',flush=True)

def verify():
    p=read(BASE/'protocol.json'); identity=digest((BASE/'protocol.json').read_bytes())
    refs=p['sources']+[p['cases'],p['parent'],p['baseline_library'],p['library'],p['model']['source'],p['model']['artifact']]
    if any(digest((ROOT/r['path']).read_bytes())!=r['sha256'] for r in refs):raise ValueError('LMR profile source changed')
    summary=read(BASE/'summary.json')
    if summary['status']!='completed':raise ValueError('LMR profile incomplete; no complete-run conclusion')
    records=[]
    for index in range(128):
        row=read(BASE/f'root-{index:03}.json'); body={k:v for k,v in row.items() if k not in ('identity','check')}
        if row['root']!=index or row['identity']!=identity or row['check']!=digest(json.dumps(body,sort_keys=True,allow_nan=False).encode()):raise ValueError('LMR profile record changed')
        data=row['records']
        if len(data)!=12:raise ValueError('LMR coverage')
        for rep in range(3):
            for name in p['profiles']:
                pair=[r for r in data if r['rep']==rep and r['profile']==name]
                if len(pair)!=2 or {r['arm'] for r in pair}!={'old','profiled'}:raise ValueError('LMR pair')
                for r in pair:
                    if r['root']!=index or r['cpu']!=[22] or r['result']['stop_reason']=='time_budget':raise ValueError('LMR root or CPU')
                    expected=p['library' if r['arm']=='profiled' else 'baseline_library']['sha256']
                    ident=r['identity']
                    if (ident['library_sha256']!=expected or ident['source_sha256']!=p['model']['source']['sha256']
                        or ident['artifact_sha256']!=p['model']['artifact']['sha256']
                        or ident['search_abi']!=(ABI if r['arm']=='profiled' else 'jungle-search-native-acc-history-direct-den-f64-v1')
                        or (r['arm']=='profiled' and ident.get('lmr_profile_abi')!=PROFILE_ABI)):
                        raise ValueError('LMR binary or model identity')
                    if r['arm']=='profiled':validate(r['lmr_profile'],r['result'])
                if comparable(pair[0]['result'])!=comparable(pair[1]['result']):raise ValueError('LMR equivalence')
        records.extend(data)
    if summary['records']!=len(records) or summary['protocol_sha256']!=identity or summary['used_seconds']>p['seconds'] or summary['statistics']!=statistics(records,p['profiles']):raise ValueError('LMR summary')
    print('verified LMR profile:',len(records),'searches; all aggregates rebuilt')

if __name__=='__main__':
    verify() if len(sys.argv)>1 and sys.argv[1]=='verify' else run()
