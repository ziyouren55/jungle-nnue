"""Replay two equally matched node budgets from compact trajectories."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from jungle_nnue.c23.logic import fingerprint, need, opening
from jungle_nnue.c26.cycles import game, decode


def read(p):
    return json.loads(p.read_bytes())


def stat(arr):
    n=len(arr)
    family=arr.reshape(n,4).mean(axis=1)
    ids=np.random.default_rng(300033).integers(n,size=(10000,n))
    lo,hi=np.quantile(family[ids].mean(axis=1),[.025,.975],method='linear')
    return [float(family.mean()),float(lo),float(hi)]


def compute(d):
    seal=read(d/'freeze.json')
    rows=seal['rows']
    n=len(rows)
    need(n==seal['n'] and 32<=n<=96 and n%16==0,'count')
    book={r['id']:r['moves'] for r in rows}
    need(len(book)==n,'unique')
    for f,moves in book.items():
        need(moves==[m.to_list() for m in opening(int(f)).moves],'opening')
    result=dict(n=n)
    prior=None
    for tier,nodes,tag in [('main',3072,seal['prior_tag']),('standard',21194,fingerprint(seal))]:
        records={}
        depth=[]
        work=[]
        with (d/(tier+'.jsonl')).open() as stream:
            for l in stream:
                x=json.loads(l)
                f=x['family']
                need(x['pair']=='E-R' and x['nodes']==nodes and x['seed'] in (2521,2522)
                     and x['side'] in (-1,1) and f in book and decode(x['moves'])[:16]==book[f],'schedule')
                key=f,x['seed'],x['side']
                job=dict(stage=tier,freeze=tag,seed=x['seed'],pair='E-R',side=x['side'],
                         nodes=nodes,family=f,prefix=book[f])
                need(key not in records and fingerprint(job)==x['key'],'identity')
                g=game(x)
                need(len(g.moves)==len(x['usage'])+16,'turns')
                for a,b in x['usage']:
                    need(0<a<=nodes and b>0,'search')
                    work.append(a)
                    depth.append(b)
                records[key]='LDW'.index(x['result'])/2
        arr=np.array([[[records[f,s,c] for c in (-1,1)] for s in (2521,2522)] for f in book])
        result[tier]=dict(wdl=[int((arr==i).sum()) for i in (1,.5,0)],score=stat(arr),
                          depth=float(np.median(depth)),mean_depth=float(np.mean(depth)),
                          nodes=float(np.mean(work)),turns=len(work))
        if prior is not None:
            gap=arr-prior
            result['delta']=stat(gap)
            result['by_line']=gap.mean(axis=(0,2)).tolist()
            result['transition']=dict(Counter('LDW'[int(u*2)]+'LDW'[int(v*2)]
                                              for u,v in zip(prior.ravel(),arr.ravel())))
        prior=arr
    return result


if __name__=='__main__':
    d=Path('.')
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        need(hashlib.sha256((d/f).read_bytes()).hexdigest()==h,f)
    x=compute(d)
    need(read(d/'scores.json')==x,'statistics')
    print(json.dumps(dict(passed=True,replayed=x['n']*8)))
