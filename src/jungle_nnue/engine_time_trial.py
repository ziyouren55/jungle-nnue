"""Offline next-iteration scheduling; no lookahead in the decision rule."""
from pathlib import Path
import subprocess
import json,statistics,time
from jungle_nnue.engine_v2_profile import ROOT
TRAIN=(0,32,64,96);TEST=(9,41,73,105)
def load(stage):
 rows=[]
 for p in (ROOT/f'artifacts/runs/engine-search/{stage}-v1').glob('record-*.json'):
  r=json.loads(p.read_text())
  if r['kind']=='timed':rows.append(r)
 return rows
def main():
 if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT):raise ValueError("freeze trial first")
 out=ROOT/'artifacts/runs/engine-search/all-time-v1';out.mkdir(parents=True,exist_ok=False)
 source=load('v2-tt-save');test=load('v2-tt-priority');ratios=[]
 for r in source:
  if r['index'] not in TRAIN:continue
  it=r['base']['result']['iterations']
  ratios += [b['seconds']/max(a['seconds'],1e-9) for a,b in zip(it,it[1:]) if a['seconds']>0]
 growth=statistics.median(ratios);results={};rows=[]
 for guard in (.5,.75,1.):
  lost=saved=eligible=0;total=0.
  for r in test:
   if r['index'] not in TEST:continue
   result=r['base']['result'];it=result['iterations'];limit=r['ms']/1000;stop=len(it);prediction=None
   for j,a in enumerate(it):
    if j<2 or it[j]['move']!=it[j-1]['move']:continue
    predicted=a['seconds']*growth
    if predicted>guard*max(0.,limit-a['cumulative_seconds']):stop=j+1;prediction=predicted;break
   lost += stop<len(it);eligible+=stop==len(it) and prediction is not None
   cost=result['seconds']-it[stop-1]['cumulative_seconds'] if prediction is not None else 0.;saved+=max(0,cost);total+=result['seconds']
   rows.append(dict(guard=guard,model=r['model'],index=r['index'],ms=r['ms'],original_depth=len(it),selected_depth=stop,prediction=prediction,saved_seconds=cost))
  results[str(guard)]=dict(lost_completed_searches=lost,stop_at_last_complete=eligible,estimated_saved_fraction=saved/total,gate=lost==0 and saved/total>=.1)
 summary=dict(growth=growth,train_indices=TRAIN,test_indices=TEST,results=results,method='offline complete-iteration replay; saved time is estimated, no real speedup claim')
 (out/'rows.json').write_text(json.dumps(rows));(out/'manifest.json').write_text(json.dumps(dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()),indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
if __name__=='__main__':main()
