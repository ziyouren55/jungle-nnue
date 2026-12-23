"""Post-run sensitivity checks from the two sealed review packages. Never used for selection."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'artifacts/runs'
OLD = ROOT / 'rl-j28/20261221-v1'
NEW = ROOT / 'rl-j30-night/20261222-v1'


def records(folder, name):
    meta = json.loads((folder/'archive.json').read_bytes())
    p=folder/meta['name']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256']
    with zipfile.ZipFile(p) as z:
        return [json.loads(line) for line in z.open(name)]


def interval(y):
    y=np.asarray(y)
    idx=np.random.default_rng(300031).integers(len(y),size=(10000,len(y)))
    low,high=np.quantile(y[idx].mean(axis=1),[.025,.975])
    return [float(y.mean()),float(low),float(high)]


def summarize(rows,a,b):
    arms = [a+'-Misty',b+'-Misty']
    ids = sorted({x['family'] for x in rows})
    by = {(x['family'],x['pair'],x['seed'],x['side']):x for x in rows}
    assert len(by)==len(rows)
    excluded = {x['family'] for x in rows if x['hits']}
    values=[]
    transition=Counter()
    for f in ids:
        dif=[]
        for s in [2521,2522]:
            for side in (-1,1):
                left,right=[by[f,pair,0 if pair=='H0-Misty' else s,side]['result'] for pair in arms]
                transition[right+left]+=1
                dif.append(('LDW'.index(left)-'LDW'.index(right))/2)
        values.append(float(np.mean(dif)))
    score=interval(values)
    selected=[v for f,v in zip(ids,values) if f not in excluded]
    std=float(np.std(values,ddof=1))
    return dict(n=len(values),delta=score,positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),
                equal=values.count(0),transition=transition,post_opening_excluded=len(excluded),
                sensitivity=interval(selected),family_sd=std)


def main():
    old=records(OLD,'external.jsonl')
    new=records(NEW,'matches/external.jsonl')
    assert not {r['family'] for r in old}.intersection(r['family'] for r in new)
    bridge=records(NEW,'matches/bridgeexternal.jsonl')
    result={a+'-'+b:summarize(new,a,b) for a,b in [('E','R'),('E','W'),('R','W'),('E','H0'),('W','H0')]}
    result['B6-B1']=summarize(bridge,'B6','B1')
    stats=json.loads((NEW/'review/scores.json').read_bytes())
    for k,t in result.items():
        assert abs(t['delta'][0]-stats['contrasts'][k]['score'][0])<1e-10
    result['C30-W-H0']=summarize(old,'W','H0')
    result['same-model-W-H0-both-pools']=summarize(old+new,'W','H0')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
