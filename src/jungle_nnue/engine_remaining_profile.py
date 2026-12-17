"""Current hash-parent exclusive profiling and a four-process root split diagnostic."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import ctypes as ct
import os,subprocess,tempfile
from pathlib import Path
from time import perf_counter,process_time
from .engine_all_screen import ROOT,CASES,INDICES,PARENT,PARENT_SHA,write,ref
from . import playground_simd as assets
from .engine import native_tt_hash
from .engine.rules import Position,Move,play,legal_moves,adjudicate
from .engine.benchmark import signature
from .engine_v2_profile import HEADER,EXPORT,PARTS,counters,compare

def instrument(tmp,manifest):
    folder=tmp/'engine/native';folder.mkdir(parents=True);(folder/'profile.h').write_text(HEADER)
    hooks={'terra_f64.cpp':[('std::vector<int> features(','features'),('void affine_layer(','affine'),('void evaluate(const Model&','network')],
           'terra_acc_f64.cpp':[('void ensure(size_t depth)','refresh'),('void evaluate(double* out,Trace* trace)','network')],
           'search_f64.cpp':[('std::vector<Move> moves(','moves'),('bool immediate_den(','den'),('void save(int depth,','store'),('void order(std::vector','order'),('if (capacity) {\n#ifdef JUNGLE_TT_PROFILE','probe')]}
    for path,sha in manifest['build']['sources'].items():
        raw=subprocess.check_output(['git','show',manifest['revision']+':'+path],cwd=ROOT)
        if assets.digest(raw)!=sha:raise ValueError('profile source changed')
        code=raw.decode();name=Path(path).name
        for anchor,part in hooks.get(name,[]):
            if code.count(anchor)!=1:raise ValueError('ambiguous hook '+anchor)
            i=code.index('{',code.index(anchor))+1;code=code[:i]+f' profile_v2::Scope timer_{part}({PARTS.index(part)});'+code[i:]
        if name in hooks:code='#include "profile.h"\n'+code
        if name=='search_f64.cpp':code+=EXPORT
        (tmp/path).write_text(code)
    return native_tt_hash.build(tmp,tmp/'build')

def binding():
    p=assets.frozen_binding(ROOT,assets.VECTOR,'H0')
    if assets.digest((ROOT/PARENT).read_bytes())!=PARENT_SHA:raise ValueError('parent drift')
    return dict(p,library=dict(path=PARENT,sha256=PARENT_SHA))

def profile():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze profile first')
    os.sched_setaffinity(0,{22});start=perf_counter();out=ROOT/'artifacts/runs/engine-search/all-profile-v1';out.mkdir(parents=True,exist_ok=False)
    p=binding();manifest=assets.read(ROOT/'artifacts/runs/engine-search/v2-tt-hash-v1/protocol.json')
    # Parent build is frozen independently of the profiling implementation.
    manifest=dict(revision=manifest['revision'],build=manifest['builds']['hash'])
    rows=[]
    with tempfile.TemporaryDirectory() as folder:
        lib,build=instrument(Path(folder),manifest)
        saved=out/'shadow.so';saved.write_bytes(lib.read_bytes());write(out/'manifest.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source=ref(Path(__file__)),parent=p['library'],parent_build=manifest,shadow=dict(**ref(saved),build=build),cases=ref(CASES),models=p['models']))
        roots=assets.read(CASES)['roots']
        for name in ('H0','M1'):
            original=assets.evaluator(ROOT,p,name);shadow=assets.evaluator(ROOT,dict(p,library=dict(path=str(saved))),name)
            try:
                a,b=map(native_tt_hash.NativeTTHashSearcher,(original,shadow))
                for i in INDICES:
                    pos=Position.from_dict(roots[i]['position']);a.search(pos,max_depth=3);b.search(pos,max_depth=3)
                    for ms in (0,100,350):
                        limits=dict(max_depth=6 if not ms else 64,max_nodes=2000000,tt_capacity=50000)
                        if ms:limits['time_limit']=ms/1000
                        before=perf_counter();r=a.search(pos,**limits).to_dict();wall=perf_counter()-before
                        if r['stop_reason']=='time_budget':limits=dict(max_depth=64,max_nodes=r['nodes'],tt_capacity=50000)
                        counters(shadow);before=perf_counter();s=b.search(pos,**limits).to_dict();elapsed=perf_counter()-before;parts=counters(shadow)
                        compare(r,s)
                        if min(parts.values())<0 or sum(parts.values())>elapsed:raise ValueError('invalid exclusive timings')
                        row=dict(model=name,index=i,ms=ms,wall=wall,shadow=elapsed,result=r,checked=signature(s),parts=parts);rows.append(row);write(out/f'record-{len(rows):03}.json',row)
                    print('profile',name,i,flush=True)
            finally:original.close();shadow.close()
    summary={}
    for name in ('H0','M1'):
        group=[r for r in rows if r['model']==name];denominator=sum(r['shadow'] for r in group);parts={k:sum(r['parts'][k] for r in group)/denominator for k in PARTS}
        summary[name]=dict(parts_fraction=parts,feature_gate=parts['features']>=.15,instrumentation_ratio=denominator/sum(r['wall'] for r in group),equal_trees=len(group))
    write(out/'summary.json',dict(results=summary,records=len(rows),used_seconds=perf_counter()-start,evidence=[ref(out/'manifest.json')]))

_WORKER=None
def initialize(name):
    global _WORKER
    ident=mp.current_process()._identity[-1];os.sched_setaffinity(0,{(16,18,20,22)[(ident-1)%4]})
    ev=assets.evaluator(ROOT,binding(),name);_WORKER=native_tt_hash.NativeTTHashSearcher(ev)
def child(task):
    state,move,depth=task;pos=Position.from_dict(state);next_pos=play(pos,Move(*move));before=process_time();t=perf_counter()
    r=_WORKER.search(next_pos,max_depth=depth-1,max_nodes=2000000,tt_capacity=50000).to_dict()
    v=-r['value'];v=(1 if v>0 else -1)*(abs(v)-1) if abs(v)>1 else v
    return dict(move=move,value=v,pv=[move,*r['pv']],nodes=r['nodes'],affinity=sorted(os.sched_getaffinity(0)),cpu=process_time()-before,wall=perf_counter()-t,child_state=next_pos.to_dict(),result=r)

def parallel():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze parallel first')
    os.sched_setaffinity(0,{22});out=ROOT/'artifacts/runs/engine-search/all-parallel-v2';out.mkdir(parents=True,exist_ok=False);start=perf_counter();p=binding();roots=assets.read(CASES)['roots'];rows=[]
    write(out/'manifest.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source=ref(Path(__file__)),cases=ref(CASES),models=p['models'],parent=p['library'],workers=4,cores=[16,18,20,22],depth=6,method='independent child roots, no shared alpha or TT; child mate distance adjusted by one'))
    for name in ('H0','M1'):
        ev=assets.evaluator(ROOT,p,name);engine=native_tt_hash.NativeTTHashSearcher(ev);source=p['models'][name]['source'];portable=assets.portable_model(str(ROOT),source['path'],source['sha256'])
        try:
            with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(name,)) as pool:
                before=perf_counter();list(pool.map(child,[(roots[0]['position'],legal_moves(Position.from_dict(roots[0]['position']))[0].to_list(),3)]*4));cold=perf_counter()-before
                for i in INDICES:
                    pos=Position.from_dict(roots[i]['position']);tasks=[(pos.to_dict(),m.to_list(),6) for m in legal_moves(pos)]
                    for rep in (0,1):
                        def serial():
                            before=perf_counter();r=engine.search(pos,max_depth=6,max_nodes=2000000,tt_capacity=50000).to_dict();return r,perf_counter()-before
                        if not rep:base,wall=serial()
                        before=perf_counter();children=list(pool.map(child,tasks));elapsed=perf_counter()-before
                        if rep:base,wall=serial()
                        for d in children:
                            r=d['result']
                            if r['completed_depth']:
                                native_tt_hash.audit_tt_hash(d['child_state'],dict(result=r,elapsed=d['wall'],native_identity=engine.identity),dict(max_depth=5,max_nodes=2000000,tt_capacity=50000),portable,engine.identity,512-len(p['unsafe_columns'][name]))
                            elif not adjudicate(Position.from_dict(d['child_state'])):raise ValueError('incomplete split child')
                        best=max(children,key=lambda d:(d['value'],-d['move'][0],-d['move'][1]))
                        if abs(best['value']-base['value'])>1e-11:raise ValueError('split minimax mismatch')
                        row=dict(model=name,index=i,rep=rep,serial=base,serial_wall=wall,parallel_wall=elapsed,cold_seconds=cold,children=children,best=best['move'],score=best['value']);rows.append(row);write(out/f'record-{len(rows):03}.json',row)
                    print('parallel',name,i,flush=True)
        finally:ev.close()
    summary={}
    for name in ('H0','M1'):
        group=[r for r in rows if r['model']==name];a=sum(r['serial_wall'] for r in group);b=sum(r['parallel_wall'] for r in group)
        summary[name]=dict(warm_time_reduction=1-b/a,worker_cpu_seconds=sum(d['cpu'] for r in group for d in r['children']),serial_wall_seconds=a,parallel_wall_seconds=b,cold_seconds=group[0]['cold_seconds'],node_multiplier=sum(d['nodes'] for r in group for d in r['children'])/sum(r['serial']['nodes'] for r in group),score_mismatches=0,gate=1-b/a>=.05)
    write(out/'summary.json',dict(results=summary,accepted=all(r['gate'] for r in summary.values()),records=len(rows),used_seconds=perf_counter()-start,evidence=[ref(out/'manifest.json')],scope='four-core diagnostic; not a production timed/cancellable engine'))
if __name__=='__main__':
    import sys
    {'profile':profile,'parallel':parallel}[sys.argv[1]]()
