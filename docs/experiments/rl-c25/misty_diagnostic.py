"""Post hoc Misty diagnostics. Run beside C24/ and C25/ after extraction."""
import json
import random
from pathlib import Path
from collections import Counter
from statistics import mean

def load(folder):
    data={}
    reasons={}
    for line in (Path(folder)/'external.jsonl').read_text().splitlines():
        row=json.loads(line)
        key=row['family'],row['side'],row['seed']%100
        arm=row['pair'].split('-')[0]
        table=data.setdefault(arm,{})
        assert key not in table
        table[key]=row['result']
        if row['result']=='D':
            reasons.setdefault(arm,Counter())[row['end']['reason']]+=1
    return data,reasons

def compare(groups):
    left=[]
    right=[]
    families=set()
    matrix=Counter()
    for data,x,y in groups:
        for k in sorted({k[0] for k in data[x]}):
            assert k not in families
            families.add(k)
            def values(a):
                return [data[a][k,c,0 if a=='H0' else s] for c in [-1,1] for s in [21,22]]
            a,b=values(x),values(y)
            left.append(a)
            right.append(b)
            matrix.update(u+v for u,v in zip(b,a))
    result=dict(families=len(left),matrix=matrix)
    for metric in ('W','D','L','score'):
        def f(g):
            return g.count(metric)/4 if metric!='score' else (g.count('W')+.5*g.count('D'))/4
        diff=[f(a)-f(b) for a,b in zip(left,right)]
        rng=random.Random(20261221)
        vals=sorted(mean(rng.choices(diff,k=len(diff))) for _ in range(10000))
        result[metric]=[round(100*x,3) for x in (mean(map(f,left)),mean(map(f,right)),mean(diff),vals[249],vals[9749])]
    return result

a,r=load('C24')
b,t=load('C25')
for x,y in [('R2','G1'),('R3','Mix')]:
    refs=json.loads(Path('C24/models.json').read_text())['models']
    now=json.loads(Path('C25/roster.json').read_text())['models']
    for seed in (21,22):
        assert refs[f'{x}-24{seed}']==now[f'{y}-25{seed}']
print(json.dumps(dict(draws24=r,draws25=t,
    A_G1=compare([(b,'A','G1')]),A_C=compare([(b,'A','C')]),A_H0=compare([(b,'A','H0')]),
    R3_H0=compare([(a,'R3','H0'),(b,'Mix','H0')]),
    R2_H0=compare([(a,'R2','H0'),(b,'G1','H0')])),indent=2))
