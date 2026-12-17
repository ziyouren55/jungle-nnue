"""Independent typed numerical prototypes, kept separate from native search."""
from pathlib import Path
import subprocess
import json,time,hashlib,os
import numpy as np
from jungle_nnue import playground_simd as assets
from jungle_nnue.engine_v2_profile import ROOT,CASES
from jungle_nnue.engine.rules import Position
from jungle_nnue.engine.context import observation
from jungle_nnue.pikafish_transfer.relations_v3 import extract
class TypedModel:
 def __init__(self,doc,kind):
  self.spec=doc['spec'];self.kind=kind;self.dtype=np.float32 if kind=='f32' else np.float64
  self.w={k:np.asarray(v,dtype=self.dtype) for k,v in doc['weights'].items()}
  self.q={};self.scales={}
  if kind in ('q8','q16'):
   for key,w in self.w.items():
    if key=='pieces.weight':
     scale=np.maximum(np.max(np.abs(w),axis=0)/32767,np.finfo(float).tiny);q=np.rint(w/scale).astype(np.int16)
    elif key.endswith('.weight'):
     high=127 if kind=='q8' else 32767;scale=np.maximum(np.max(np.abs(w),axis=1)/high,np.finfo(float).tiny);q=np.rint(w/scale[:,None]).astype(np.int8 if kind=='q8' else np.int16)
    else:continue
    self.q[key]=q;self.scales[key]=scale
 def affine(self,key,bias,x):
  if key not in self.q:return np.einsum('ij,j->i',self.w[key],x,optimize=False,dtype=self.dtype)+self.w[bias]
  high=127 if self.kind=='q8' else 32767;scale=max(np.max(np.abs(x))/high,np.finfo(float).tiny);qx=np.rint(x/scale).astype(np.int32)
  # int64 prevents all 529/128-column worst-case accumulator overflow.
  y=np.einsum('ij,j->i',self.q[key],qx,optimize=False,dtype=np.int64,casting='unsafe')
  return y*self.scales[key]*scale+self.w[bias]
 def predict(self,record):
  item=extract(record,self.spec);u=[];half=self.spec['hidden']//2
  for ids in item.views:
   if 'pieces.weight' in self.q:front=self.q['pieces.weight'][list(ids)].sum(axis=0,dtype=np.int64)*self.scales['pieces.weight']+self.w['hidden_bias']
   else:front=self.w['pieces.weight'][list(ids)].sum(axis=0,dtype=self.dtype)+self.w['hidden_bias']
   front=np.clip(front,0,self.dtype(255/128));u.append(front[:half]*front[half:]/self.dtype(4))
  first=self.affine('fc0.weight','fc0.bias',np.concatenate((*u,np.asarray(item.context,dtype=self.dtype))))
  def activate(v,scale):
   x=v/self.dtype(scale);return np.concatenate((np.minimum(x*x,self.dtype(127/128)),np.clip(x,0,self.dtype(127/128))))
  h0=activate(first,2);h1=activate(self.affine('fc1.weight','fc1.bias',h0),1)
  logits=self.affine('fc2.weight','fc2.bias',np.concatenate((h0,h1)));skip=first[-2]-first[-1];logits[0]+=skip;logits[1]-=skip
  exp=np.exp(logits-logits.max());return exp/exp.sum()
 def active_bytes(self):
  return sum((self.q.get(k,v)).nbytes for k,v in self.w.items())+sum(v.nbytes for v in self.scales.values())
def main():
 if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT):raise ValueError("freeze trial first")
 os.sched_setaffinity(0,{22});out=ROOT/'artifacts/runs/engine-search/all-precision-v1';out.mkdir(parents=True,exist_ok=False)
 p=assets.frozen_binding(ROOT,assets.VECTOR,'H0');roots=assets.read(CASES)['roots'];report={};rows=[]
 for name in ('H0','M1'):
  source=p['models'][name]['source'];doc=assets.read(ROOT/source['path']);models={k:TypedModel(doc,k) for k in ('f64','f32','q8','q16')};errors={k:[] for k in models};times={k:0. for k in models}
  for i,r in enumerate(roots):
   record=observation(Position.from_dict(r['position']));values={k:m.predict(record) for k,m in models.items()};gold=values['f64']
   for k,v in values.items():errors[k].append(float(np.max(np.abs(v-gold))))
   rows.append(dict(model=name,index=i,probabilities={k:v.tolist() for k,v in values.items()}))
   if i in (0,9,32,41,64,73,96,105):
    order=list(models);order=order[i%4:]+order[:i%4]
    for k in order:
     before=time.perf_counter()
     for _ in range(64):models[k].predict(record)
     times[k]+=time.perf_counter()-before
  report[name]={k:dict(max_probability_error=max(errors[k]),mean_probability_error=float(np.mean(errors[k])),seconds=times[k],active_weight_bytes=m.active_bytes(),speedup=times['f64']/times[k],error_gate=max(errors[k])<=1e-3) for k,m in models.items()}
 result=dict(source_hashes={n:p['models'][n]['source']['sha256'] for n in ('H0','M1')},results=report,backend='NumPy typed reference; not native search',limits=dict(max_probability_error=1e-3),states=256)
 (out/'rows.json').write_text(json.dumps(rows));(out/'manifest.json').write_text(json.dumps(dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()),indent=2));(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
