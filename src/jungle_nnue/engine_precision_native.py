"""Native mixed precision trial; exact feature accumulator, typed dense layers."""
import ctypes as ct
import json,os,subprocess
from pathlib import Path
from time import perf_counter
from statistics import median
import numpy as np
from .engine_precision_trial import TypedModel
from .engine_all_screen import ROOT,CASES,INDICES,PARENT,PARENT_SHA,write,ref
from . import playground_simd as assets
from .engine.native_tt_hash import NativeTTHashSearcher
from .engine.native_simd import SOURCES
from .engine.native_terra import FLAGS
from .engine.rules import Position
from .engine.context import observation
from .engine.verification import independent_moves,independent_play,independent_outcome

ABI='jungle-f64-acc-typed-dense-v1'
def build(root,out,mode,ubsan=False):
    if mode not in (32,8,16):raise ValueError('unknown precision')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    flags=[*FLAGS,'-DJUNGLE_SIMD_FRONT','-DJUNGLE_SIMD_BLOCK','-DJUNGLE_TT_HASH',f'-DJUNGLE_PRECISION={mode}']
    if ubsan:flags.remove('-O3');flags+=['-O1','-fsanitize=undefined','-fno-sanitize-recover=all']
    lib=out/f'libjungle_dense_{mode}.so'
    try:subprocess.run(['c++',*flags,str(root/'engine/native/terra_simd_acc_f64.cpp'),str(root/'engine/native/search_simd_direct_den_acc_f64.cpp'),'-o',str(lib)],check=True,capture_output=True,timeout=60)
    except subprocess.CalledProcessError as exc:raise RuntimeError(exc.stderr.decode()) from exc
    return lib,dict(flags=flags,sources={p:assets.digest((root/p).read_bytes()) for p in (*SOURCES,'engine/native/terra_precision.h')})

class Hybrid(TypedModel):
    def __init__(self,doc,mode):
        super().__init__(doc,'f64' if mode==32 else f'q{mode}')
        self.mode=mode;self.q.pop('pieces.weight',None)
    def affine(self,key,bias,x):
        if self.mode!=32:return super().affine(key,bias,x)
        w=self.w[key].astype(np.float32);a=x.astype(np.float32);y=np.zeros(len(w),dtype=np.float32)
        for j in range(len(a)):y+=w[:,j]*a[j]
        return (y+self.w[bias].astype(np.float32)).astype(np.float64)

def audit(state,r,limits,model,elapsed,tolerance):
    if not r['root_restored'] or not 0<r['completed_depth']<=limits['max_depth'] or not 0<r['nodes']<=limits['max_nodes']:raise ValueError('precision root/budget')
    if not 0<=r['seconds']<=elapsed<30 or len(r['iterations'])!=r['completed_depth']:raise ValueError('precision iterations/watchdog')
    reason=r['stop_reason']
    if reason=='time_budget' and r['seconds']<limits['time_limit']:raise ValueError('early clock')
    if reason=='node_budget' and r['nodes']!=limits['max_nodes']:raise ValueError('early node stop')
    if reason=='max_depth' and r['completed_depth']!=limits['max_depth']:raise ValueError('early depth stop')
    if reason not in ('time_budget','node_budget','max_depth','proven_win','proven_loss'):raise ValueError('unknown stop')
    if reason.startswith('proven_') and (1 if reason=='proven_win' else -1)*r['value']!=10000-len(r['pv']):raise ValueError('bad proof distance')
    count=0
    for depth,it in enumerate(r['iterations'],1):
        count+=it['nodes']
        if it['depth']!=depth or it['cumulative_nodes']!=count or count>r['nodes'] or not it['pv'] or len(it['pv'])>depth+2:raise ValueError('iteration accounting')
        pos=state
        for move in it['pv']:
            if tuple(move) not in independent_moves(pos):raise ValueError('illegal PV')
            pos=independent_play(pos,move)
        end=independent_outcome(pos)
        if end:value=(10000-len(it['pv']))*end['winner']*state['side'] if end['winner'] else 0.
        else:
            w,l,_=model.predict(observation(Position.from_dict(pos)));value=(w-l)*(1 if pos['side']==state['side'] else -1)
        if abs(value-it['value'])>tolerance:raise ValueError('hybrid leaf reference')
    if any(r[k]!=r['iterations'][-1][k] for k in ('move','pv','value')):raise ValueError('unpublished iteration')

def run():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze precision first')
    os.sched_setaffinity(0,{22});out=ROOT/'artifacts/runs/engine-search/all-precision-native-v1';out.mkdir(parents=True,exist_ok=False);start=perf_counter()
    p=assets.frozen_binding(ROOT,assets.VECTOR,'H0');roots=assets.read(CASES)['roots']
    libs={0:dict(path=PARENT,sha256=PARENT_SHA)}
    for mode in (32,8,16):
        lib,info=build(ROOT,out/str(mode),mode);libs[mode]=dict(**ref(lib),build=info)
    write(out/'manifest.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source=ref(Path(__file__)),cases=ref(CASES),models=p['models'],libraries=libs,gate=dict(probability_error=1e-3,time_reduction=.05,move_changes=0),precision='F64 features/accumulator/activations, typed dense layers only'))
    rows=[];numerical=[];report={}
    for name in ('H0','M1'):
        doc=assets.read(ROOT/p['models'][name]['source']['path']);models={m:Hybrid(doc,m) for m in (32,8,16)}
        engines={};handles=[];errors={m:[] for m in (32,8,16)};reference_errors={m:[] for m in (32,8,16)}
        try:
            for mode in libs:
                ev=assets.evaluator(ROOT,dict(p,library=libs[mode]),name);handles.append(ev);e=NativeTTHashSearcher(ev)
                if mode:
                    ev.lib.jungle_precision_mode.restype=ct.c_int;ev.lib.jungle_precision_abi.restype=ct.c_char_p
                    if ev.lib.jungle_precision_mode()!=mode or ev.lib.jungle_precision_abi()!=ABI.encode():raise ValueError('precision identity')
                    e.identity.update(precision_abi=ABI,dense_precision=mode)
                engines[mode]=e;e.search(Position.from_dict(roots[0]['position']),max_depth=3)
            for i,r in enumerate(roots):
                pos=Position.from_dict(r['position']);values={m:np.asarray(e.evaluator.probabilities(pos)) for m,e in engines.items()};checks={m:models[m].predict(observation(pos)) for m in models}
                for m in models:
                    errors[m].append(float(np.max(np.abs(values[m]-values[0]))));reference_errors[m].append(float(np.max(np.abs(values[m]-checks[m]))))
                numerical.append(dict(model=name,index=i,native={m:v.tolist() for m,v in values.items()},reference={m:v.tolist() for m,v in checks.items()}))
            for j,i in enumerate(INDICES):
                pos=Position.from_dict(roots[i]['position'])
                for kind,rep in (('fixed',0),('fixed',1),('timed',0)):
                    row=dict(model=name,index=i,kind=kind,rep=rep,decisions={});order=list(libs);shift=(j+rep)%4;order=order[shift:]+order[:shift]
                    if rep:order.reverse()
                    for mode in order:
                        limits=dict(max_depth=6 if kind=='fixed' else 64,max_nodes=2000000,tt_capacity=50000)
                        if kind=='timed':limits['time_limit']=.1
                        before=perf_counter();r=engines[mode].search(pos,**limits).to_dict();d=dict(result=r,elapsed=perf_counter()-before,identity=engines[mode].identity,limits=limits)
                        if mode:
                            try:audit(pos.to_dict(),r,limits,models[mode],d['elapsed'],2e-6 if mode==32 else 1e-10)
                            except ValueError as exc:d['audit_error']=str(exc)
                        row['decisions'][str(mode)]=d
                    rows.append(row)
                    write(out/f'record-{len(rows):03}.json',row)
                print(name,i,flush=True)
            group=[r for r in rows if r['model']==name and r['kind']=='fixed'];report[name]={}
            base=sum(r['decisions']['0']['elapsed'] for r in group)
            for m in models:
                selected=[r['decisions'][str(m)] for r in group];gain=1-sum(d['elapsed'] for d in selected)/base
                changes=sum(r['decisions']['0']['result']['move']!=r['decisions'][str(m)]['result']['move'] for r in group)
                score_error=max(abs(r['decisions']['0']['result']['value']-r['decisions'][str(m)]['result']['value']) for r in group)
                bad=sum(bool(r['decisions'][str(m)].get('audit_error')) for r in rows if r['model']==name)
                mid=median(1-sum(r['decisions'][str(m)]['elapsed'] for r in group if r['index']==i)/sum(r['decisions']['0']['elapsed'] for r in group if r['index']==i) for i in INDICES)
                report[name][str(m)]=dict(max_probability_error=max(errors[m]),reference_error=max(reference_errors[m]),time_reduction=gain,median_root_reduction=mid,move_changes=changes,max_score_error=score_error,audit_errors=bad,gate=max(errors[m])<=1e-3 and max(reference_errors[m])<=(2e-6 if m==32 else 1e-10) and bad==0 and changes==0 and score_error<=1e-3 and gain>=.05 and mid>0)
        finally:
            for h in handles:h.close()
    write(out/'numerical.json',numerical);write(out/'summary.json',dict(results=report,accepted=[m for m in ('32','8','16') if all(report[n][m]['gate'] for n in report)],used_seconds=perf_counter()-start,records=len(rows),numerical_states=len(numerical),evidence=[ref(out/'manifest.json'),ref(out/'numerical.json')]))
if __name__=='__main__':run()
