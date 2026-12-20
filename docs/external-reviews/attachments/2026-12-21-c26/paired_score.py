"""C26-v1. NumPy. Only score a complete schedule after replay and binding checks."""
from pathlib import Path
import json,sys,csv,collections
import numpy as np
P=json.loads(Path(__file__).with_name('protocol.json').read_text())
def check(x,msg):
    if not x: raise ValueError(msg)
def load(root,name,families):
    ext=name=='external'
    arms=P['external_arms'] if ext else ['B-A']
    expected={(a+'-Misty' if ext else a,f,s,c) for f in families for a in arms
              for s in ([0] if a=='H0' else P['seeds']) for c in [-1,1]}
    table={}
    with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as h:
        for r in csv.DictReader(h):
            key=r['pair'],int(r['family']),int(r['seed']),int(r['side'])
            check(key in expected and r['result'] in ('L','D','W'),str(key))
            expected.remove(key)
            table[key]=r['result']
    check(not expected,'missing games: '+str(len(expected)))
    return {a:np.array([[[('L','D','W').index(table[a+'-Misty' if ext else a,f,s,c]) for c in [-1,1]]
               for s in ([0] if a=='H0' else P['seeds'])] for f in families],dtype=float) for a in arms}
def ci_gen(n):
    rng=np.random.default_rng(P['bootstrap_seed'])
    idx=rng.integers(0,n,size=(P['bootstrap_draws'],n))
    def ci(x):
        y=np.asarray(x).reshape(n,-1).mean(axis=1)
        lo,hi=np.quantile(y[idx].mean(axis=1),[.025,.975],method='linear')
        return dict(point=float(y.mean()),lo=float(lo),hi=float(hi))
    return ci
def summary(t):
    return {k:dict(W=int((v==2).sum()),D=int((v==1).sum()),L=int((v==0).sum()),score=float(v.mean()/2)) for k,v in t.items()}
def seeds(d):return (d.mean(axis=(0,2))/2).tolist()
def compare(b,a,ci):
    d=b-a
    left,right=np.broadcast_arrays(a,b)
    M=collections.Counter('LDW'[int(x)]+'LDW'[int(y)] for x,y in zip(left.flat,right.flat))
    return dict(score=ci(d/2),seed_scores=seeds(d),**{k:ci((b==i)*1.-(a==i)*1.) for i,k in enumerate('LDW')},
        from_to={x+y:M[x+y] for x in 'LDW' for y in 'LDW'})
def score(root):
    book=json.loads((root/'schedule.json').read_text())
    n=book['N']
    x,i=book['external'],book['internal']
    check(n in P['external_profiles'] and len(x)==n and len(i)==128 and len(set(x+i))==len(x+i),'schedule')
    for f,k in [(x,'external_seed_start'),(i,'internal_seed_start')]:
        check(f==sorted(f) and all(type(v)==int and P[k]<=v<P[k]+1000000 for v in f),'family ids')
    t=load(root,'external',x)
    ci=ci_gen(n)
    out={'N':n,'external':summary(t),'contrasts':{}}
    for b,a in [('B','A'),('B','H0'),('B','Mix'),('Mix','H0'),('A','H0')]:
        out['contrasts'][b+'-'+a]=compare(t[b],t[a],ci)
    ic=ci_gen(len(i))
    vals=[]
    for name in ['main','standard']:
        a=load(root,name,i)['B-A']
        vals.append(a)
        out[name]=dict(**summary({'BA':a}),paired=ic(a/2),by_seed=seeds(a))
    out['high_minus_low']=ic((vals[1]-vals[0])/2)
    q=out['contrasts']['B-A'];g=P['gates']
    gate=dict(effect=q['score']['point']>=g['delta_min'],positive=q['score']['lo']>g['lo_strict'],
        seeds=min(q['seed_scores'])>g['seed_delta_strict'],wins=q['W']['point']>g['win_delta_strict'],
        losses=q['L']['point']<=g['loss_delta_max'],H0=out['contrasts']['B-H0']['score']['point']>g['B_minus_H0_strict'],
        internal=min(v.mean()/2 for v in vals)>=g['internal_score_min'])
    out.update(gates={k:bool(v) for k,v in gate.items()},eligible_for_confirmation=all(gate.values()))
    return out
if __name__=='__main__':
    print(json.dumps(score(Path(sys.argv[1])),indent=2,allow_nan=False))
