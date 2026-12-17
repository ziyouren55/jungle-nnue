"""Frozen independent engineering screens; scores, PV and time remain separate."""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
import json,os,subprocess,sys
from . import playground_simd as assets
from .engine.native_tt_hash import NativeTTHashSearcher,audit_tt_hash,HASH_ABI
from .engine.rules import Position
from .engine_v2_profile import ROOT,CASES
INDICES=(0,9,32,41,64,73,96,105)
PARENT='artifacts/runs/engine-search/v2-tt-hash-v1/hash/libjungle_simd_tt_hash_f64.so'
PARENT_SHA='7fee5291ca3652b5181be839b795ea1b51b778aa1ae018dc6218961559b2de19'
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def ref(p):return dict(path=str(p.relative_to(ROOT)),sha256=assets.digest(p.read_bytes()))
def checksum(v):return assets.digest(json.dumps(v,sort_keys=True,allow_nan=False).encode())
def score(r):return r['completed_depth'],r['stop_reason'],[(x['depth'],x['value']) for x in r['iterations']],r['value']
def auditor(state,d,limits,portable,variant,safe):
 if variant.get('flags',0):
  from .engine.native_all import audit_all
  return audit_all(state,d,limits,portable,d['native_identity'],safe)
 return audit_tt_hash(state,d,limits,portable,d['native_identity'],safe)
def identity(protocol,library,model,flags):
 expected=assets.expected_identity(dict(protocol,library=library),'avx2',model);expected['tt_hash_abi']=HASH_ABI
 if flags:
  from .engine.native_all import EXPLORE_ABI
  expected.update(explore_abi=EXPLORE_ABI,explore_flags=flags)
 return expected
def summarize(rows,c):
 out={}
 indices=c.get('indices',INDICES)
 for v in c['variants'][1:]:
  name=v['id'];out[name]={}
  for m in ('H0','M1'):
   g=[r for r in rows if r['kind']=='fixed' and r['model']==m];times={a:sum(r['decisions'][a]['elapsed'] for r in g) for a in ('base',name)}
   mismatch=sum(score(r['decisions']['base']['result'])!=score(r['decisions'][name]['result']) for r in g)
   errors=sum(bool(r['decisions'][name].get('audit_error')) for r in g)
   full=[i for i in indices if all(r['decisions'][a]['result']['completed_depth']==c.get('depth',6) for r in g if r['index']==i for a in ('base',name))]
   gain=1-times[name]/times['base'];mid=median(1-median(r['decisions'][name]['elapsed'] for r in g if r['index']==i)/median(r['decisions']['base']['elapsed'] for r in g if r['index']==i) for i in full)
   timed={}
   for ms in c.get('times',[100,350]):
    batch=[r for r in rows if r['kind']=='timed' and r['model']==m and r['ms']==ms]
    timed[str(ms)]={a:dict(nps=sum(r['decisions'][a]['result']['nodes'] for r in batch)/sum(r['decisions'][a]['elapsed'] for r in batch),depth=median(r['decisions'][a]['result']['completed_depth'] for r in batch),errors=sum(bool(r['decisions'][a].get('audit_error')) for r in batch)) for a in ('base',name)}
   out[name][m]=dict(seconds=times,time_reduction=gain,median_root_reduction=mid,score_mismatches=mismatch,audit_errors=errors,full_roots=len(full),nodes={a:sum(r['decisions'][a]['result']['nodes'] for r in g) for a in ('base',name)},timed=timed,gate=len(full)>=c.get('minimum_full_roots',1) and mismatch==0 and errors==0 and all(t[name]['errors']==0 for t in timed.values()) and gain>=.05 and mid>0)
 return out
def run(stage):
 cp=ROOT/f'configs/experiments/engine-search/all-{stage}.json';c=assets.read(cp)
 if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze screen first')
 out=ROOT/f'artifacts/runs/engine-search/all-{stage}-v1';out.mkdir(parents=True,exist_ok=False);os.sched_setaffinity(0,{22});start=perf_counter()
 p=assets.frozen_binding(ROOT,assets.VECTOR,'H0');assets.frozen_binding(ROOT,assets.VECTOR,'M1')
 if assets.digest((ROOT/PARENT).read_bytes())!=PARENT_SHA:raise ValueError('parent changed')
 libs={}
 for v in c['variants']:
  if v.get('flags',0):
   from .engine.native_all import build
   lib,build_info=build(ROOT,out/v['id'],v['flags']);libs[v['id']]=dict(**ref(lib),build=build_info)
  else:libs[v['id']]=dict(path=PARENT,sha256=PARENT_SHA)
 meta=dict(stage=stage,revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source=ref(Path(__file__)),config=ref(cp),cases=ref(CASES),protocol=ref(ROOT/assets.PROTOCOL_PATH),models=p['models'],unsafe_columns=p['unsafe_columns'],libraries=libs)
 write(out/'protocol.json',meta);bound=assets.digest((out/'protocol.json').read_bytes());cases=assets.read(CASES)['roots'];rows=[]
 with ExitStack() as stack:
  engines={};portable={}
  for m in ('H0','M1'):
   source=p['models'][m]['source'];portable[m]=assets.portable_model(str(ROOT),source['path'],source['sha256']);engines[m]={}
   for v in c['variants']:
    model=assets.evaluator(ROOT,dict(p,library=libs[v['id']]),m);stack.callback(model.close)
    if v.get('flags',0):
     from .engine.native_all import NativeAllSearcher
     e=NativeAllSearcher(model,v['flags'])
    else:e=NativeTTHashSearcher(model)
    if e.identity!=identity(p,libs[v['id']],m,v.get('flags',0)):raise ValueError('identity differs')
    engines[m][v['id']]=e;e.search(Position.from_dict(cases[0]['position']),max_depth=3,tt_capacity=v.get('capacity',50000))
  for j,i in enumerate(c.get('indices',INDICES)):
   pos=Position.from_dict(cases[i]['position'])
   for m in ('H0','M1')[::(-1 if j%2 else 1)]:
    for kind,rep,ms in [('fixed',r,None) for r in range(2)]+[('timed',0,t) for t in c.get('times',[100,350])]:
     if perf_counter()-start>c.get('seconds',240)-10:raise TimeoutError('screen budget')
     row=dict(kind=kind,index=i,model=m,rep=rep,decisions={})
     if ms is not None:row['ms']=ms
     shift=(j+rep)%len(c['variants']);order=c['variants'][shift:]+c['variants'][:shift]
     if rep%2:order=order[::-1]
     for v in order:
      limits=dict(max_depth=c.get('depth',6) if kind=='fixed' else 64,max_nodes=2000000,tt_capacity=v.get('capacity',50000))
      if ms is not None:limits['time_limit']=ms/1000
      e=engines[m][v['id']];begin=perf_counter();result=e.search(pos,**limits).to_dict();d=dict(result=result,elapsed=perf_counter()-begin,native_identity=e.identity,limits=limits)
      if v.get('flags',0):d['extra_stats']=e.extra_stats()
      if v.get('flags',0)&320:d['lmr_profile']=e.lmr_profile()
      if kind=='fixed' and result['stop_reason']=='node_budget':raise ValueError('incomplete depth')
      try:auditor(pos.to_dict(),d,limits,portable[m],v,512-len(p['unsafe_columns'][m]))
      except ValueError as exc:d['audit_error']=str(exc)
      row['decisions'][v['id']]=d
     row['identity']=bound;row['check']=checksum(row);write(out/f'record-{len(rows):03}.json',row);rows.append(row)
   print(stage,i,len(rows),flush=True)
 r=dict(stage=stage,protocol_sha256=bound,used_seconds=perf_counter()-start,records=len(rows),results=summarize(rows,c));r['accepted']=[n for n,models in r['results'].items() if all(x['gate'] for x in models.values())];write(out/'summary.json',r)
 if c.get('acceptance')=='M1_primary_H0_protection':
  r['application_accepted']=[n for n,m in r['results'].items() if m['M1']['gate'] and m['H0']['score_mismatches']==0 and m['H0']['audit_errors']==0 and m['H0']['time_reduction']>=-.02 and all(t[n]['errors']==0 for t in m['H0']['timed'].values())]
  write(out/'summary.json',r)
def verify(stage,export=False):
 out=ROOT/f'artifacts/runs/engine-search/all-{stage}-v1';p=assets.read(out/'protocol.json');c=assets.read(ROOT/p['config']['path']);bound=assets.digest((out/'protocol.json').read_bytes())
 for r in [p[k] for k in ('source','config','cases','protocol')]+list(p['libraries'].values())+[m[k] for m in p['models'].values() for k in ('source','artifact')]:
  actual=assets.digest((ROOT/r['path']).read_bytes())
  if actual!=r['sha256'] and r['path']==p['source']['path']:
   actual=assets.digest(subprocess.check_output(['git','show',p['revision']+':'+r['path']],cwd=ROOT))
  if actual!=r['sha256']:raise ValueError('source changed')
 rows=[];schedule=set();cases=assets.read(CASES)['roots']
 for file in sorted(out.glob('record-*.json')):
  r=assets.read(file);check=r.pop('check')
  if r['identity']!=bound or checksum(r)!=check:raise ValueError('record checksum')
  key=(r['kind'],r['model'],r['index'],r.get('ms',r['rep']))
  if key in schedule:raise ValueError('duplicate record')
  schedule.add(key);m=r['model'];source=p['models'][m]['source'];portable=assets.portable_model(str(ROOT),source['path'],source['sha256'])
  if set(r['decisions'])!={v['id'] for v in c['variants']}:raise ValueError('variants missing')
  for v in c['variants']:
   d=r['decisions'][v['id']]
   if d['native_identity']!=identity(p,p['libraries'][v['id']],m,v.get('flags',0)):raise ValueError('saved identity')
   if not d.get('audit_error'):auditor(cases[r['index']]['position'],d,d['limits'],portable,v,512-len(p['unsafe_columns'][m]))
  rows.append(r)
 indices=c.get('indices',INDICES)
 expected={('fixed',m,i,r) for m in ('H0','M1') for i in indices for r in range(2)}|{('timed',m,i,t) for m in ('H0','M1') for i in indices for t in c.get('times',[100,350])}
 result=assets.read(out/'summary.json')
 if schedule!=expected or result['results']!=summarize(rows,c) or result['records']!=len(rows) or result['used_seconds']>c.get('seconds',240):raise ValueError('summary mismatch')
 print('verified',stage,len(rows),'records')
 if export:result['evidence']=[ref(out/'protocol.json'),ref(out/'summary.json')];write(ROOT/f'docs/experiments/engine-search-v1/all-{stage}-summary.json',result)
 return result
if __name__=='__main__':
 stage=sys.argv[1];cmd=sys.argv[2] if len(sys.argv)>2 else 'run'
 if cmd=='run':run(stage)
 elif cmd in ('verify','export'):verify(stage,cmd=='export')
 else:raise SystemExit('STAGE run | verify | export')
