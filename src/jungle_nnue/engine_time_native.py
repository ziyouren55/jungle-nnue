"""Independent actual scheduler following the frozen offline calibration."""
import ctypes as ct
import os,subprocess
from pathlib import Path
from time import perf_counter
from .engine_all_screen import ROOT,CASES,PARENT,PARENT_SHA,write,ref
from . import playground_simd as assets
from .engine.native_tt_hash import NativeTTHashSearcher,audit_tt_hash
from .engine.native_search import REASONS
from .engine.native_terra import FLAGS
from .engine.native_simd import SOURCES
from .engine.rules import Position
ABI='jungle-stable-complete-time-predict-v1'
INDICES=(4,13,38,47,68,85,110,119)
class TimeSearcher(NativeTTHashSearcher):
    reasons=(*REASONS,'time_managed')
    def __init__(self,ev):
        super().__init__(ev);self.lib.jungle_time_predict_abi.restype=ct.c_char_p
        if self.lib.jungle_time_predict_abi()!=ABI.encode():raise ValueError('scheduler identity')
        self.identity['time_predict_abi']=ABI
def run():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze scheduler first')
    os.sched_setaffinity(0,{22});start=perf_counter();out=ROOT/'artifacts/runs/engine-search/all-time-native-v1';out.mkdir(parents=True,exist_ok=False)
    flags=[*FLAGS,'-DJUNGLE_SIMD_FRONT','-DJUNGLE_SIMD_BLOCK','-DJUNGLE_TT_HASH','-DJUNGLE_TIME_PREDICT'];lib=out/'time.so'
    subprocess.run(['c++',*flags,str(ROOT/'engine/native/terra_simd_acc_f64.cpp'),str(ROOT/'engine/native/search_simd_direct_den_acc_f64.cpp'),'-o',str(lib)],check=True,capture_output=True,timeout=60)
    p=assets.frozen_binding(ROOT,assets.VECTOR,'H0');roots=assets.read(CASES)['roots'];write(out/'manifest.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source=ref(Path(__file__)),sources={s:ref(ROOT/s) for s in SOURCES},models=p['models'],library=ref(lib),parent=dict(path=PARENT,sha256=PARENT_SHA),cases=ref(CASES),indices=INDICES,growth=3.1626194702490724,guard=.75,gate=dict(lost_complete=0,time_reduction=.1)))
    rows=[]
    for name in ('H0','M1'):
        a=assets.evaluator(ROOT,dict(p,library=dict(path=PARENT)),name);b=assets.evaluator(ROOT,dict(p,library=dict(path=str(lib))),name);engines=dict(base=NativeTTHashSearcher(a),candidate=TimeSearcher(b));source=p['models'][name]['source'];portable=assets.portable_model(str(ROOT),source['path'],source['sha256'])
        try:
            for i in INDICES:
                pos=Position.from_dict(roots[i]['position'])
                for ms in (100,350):
                    for rep in (0,1):
                        row=dict(model=name,index=i,ms=ms,rep=rep,decisions={});limits=dict(max_depth=64,max_nodes=2000000,time_limit=ms/1000,tt_capacity=50000)
                        for key in ('base','candidate')[::(-1 if rep else 1)]:
                            e=engines[key];before=perf_counter();r=e.search(pos,**limits).to_dict();d=dict(result=r,elapsed=perf_counter()-before,native_identity=e.identity)
                            identity={k:v for k,v in e.identity.items() if k!='time_predict_abi'};normal={**r};lim=dict(limits)
                            if r['stop_reason']=='time_managed':
                                it=r['iterations']
                                if len(it)<3 or it[-1]['move']!=it[-2]['move'] or not it[-1]['seconds']*3.1626194702490724>.75*max(0,ms/1000-it[-1]['cumulative_seconds']):raise ValueError('scheduler predicate')
                                normal['stop_reason']='max_depth';lim['max_depth']=r['completed_depth']
                            audit_tt_hash(pos.to_dict(),dict(d,result=normal,native_identity=identity),lim,portable,identity,512-len(p['unsafe_columns'][name]));row['decisions'][key]=d
                        rows.append(row);write(out/f'record-{len(rows):03}.json',row)
                print('scheduler',name,i,flush=True)
        finally:a.close();b.close()
    report={}
    for name in ('H0','M1'):
        g=[r for r in rows if r['model']==name];lost=sum(r['decisions']['candidate']['result']['completed_depth']<r['decisions']['base']['result']['completed_depth'] for r in g);gain=1-sum(r['decisions']['candidate']['elapsed'] for r in g)/sum(r['decisions']['base']['elapsed'] for r in g)
        report[name]=dict(lost_completed_searches=lost,time_reduction=gain,managed=sum(r['decisions']['candidate']['result']['stop_reason']=='time_managed' for r in g),records=len(g),gate=lost==0 and gain>=.1)
    write(out/'summary.json',dict(results=report,accepted=all(r['gate'] for r in report.values()),used_seconds=perf_counter()-start,records=len(rows),evidence=[ref(out/'manifest.json')]))
if __name__=='__main__':run()
