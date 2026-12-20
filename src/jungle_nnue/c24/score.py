"""Predeclared family-level summaries. Each H0-Misty game counts once."""
from collections import Counter
import random
from statistics import mean

def interval(values, cfg):
    rng=random.Random(cfg['bootstrap_seed'])
    n=len(values)
    vals=sorted(sum(rng.choices(values,k=n))/n for _ in range(cfg['bootstrap_count']))
    def q(p):
        x=(len(vals)-1)*p
        i=int(x)
        return vals[i]+(x-i)*(vals[i+1]-vals[i])
    return [q(.025),q(.975)],[q(.025/3),q(1-.025/3)]


def analyze(rows,ids,cfg,external):
    data={(r['pair'],r['family'],r['seed'],r['side']):r['result'] for r in rows}
    if len(data)!=len(rows):
        raise ValueError('duplicate game')
    pairs=['H0-Misty']+[a+'-Misty' for a in cfg.get('external_arms',['R1','R2','R3'])] if external else cfg['pairs']
    seeds=cfg['seeds']
    numerical={'W':1,'D':.5,'L':0}
    scores={}
    diffs={}
    for pair in pairs:
        group=[0] if pair=='H0-Misty' else seeds
        def results(k):
            return [data[pair,k,s,c] for s in group for c in (1,-1)]
        ys=[mean(numerical[v] for v in results(k)) for k in ids]
        tally=Counter(v for k in ids for v in results(k))
        ci,adjusted=interval(ys,cfg)
        scores[pair]=dict(n=sum(tally.values()),wdl=[tally[v] for v in 'WDL'],rate=mean(ys),ci=ci,
                          adjusted=adjusted,seed={str(s):mean(numerical[data[pair,k,s,c]] for k in ids
                                                           for c in (1,-1)) for s in group})
    comparisons=([(p,'H0-Misty') for p in pairs[1:]] if external else
                 [('R2-H0','R3-H0'),('R1-H0','R3-H0'),('R2-H0','R1-H0')])
    comparisons=comparisons+cfg.get('external_refs',[]) if external else cfg.get('comparisons',comparisons)
    for p,b in comparisons:
        ds=[]
        mat=Counter({x+y:0 for x in 'WDL' for y in 'WDL'})
        for k in ids:
            local=[]
            for s in seeds:
                for c in (1,-1):
                    x=data[b,k,0 if b=='H0-Misty' else s,c]
                    y=data[p,k,s,c]
                    mat[x+y]+=1
                    local.append(numerical[y]-numerical[x])
            ds.append(mean(local))
        ci,adj=interval(ds,cfg)
        delta=[x/scores[p]['n']-y/scores[b]['n'] for x,y in zip(scores[p]['wdl'],scores[b]['wdl'])]
        diffs[p+'/'+b]=dict(matrix=mat,delta=mean(ds),ci=ci,adjusted=adj,wdl=delta)
    if len(rows)!=sum(x['n'] for x in scores.values()):
        raise ValueError('unexpected games')
    return dict(scores=scores,diffs=diffs)


def decision(tables):
    main=tables['main']['scores']
    high=tables['standard']['scores']
    ext=tables['external']['diffs']
    superior=[]
    gates={}
    for group in ('R3','R2','R1'):
        def beats(other):
            key=group+'-'+other
            if key in main:
                return main[key]['adjusted'][0]>.5
            return main[other+'-'+group]['adjusted'][1]<.5
        if all(beats(x) for x in ('R1','R2','R3') if x!=group):
            superior.append(group)
        r=main[group+'-H0']
        m=ext[group+'-Misty/H0-Misty']
        gates[group]=dict(replicated=min(r['seed'].values())>.5 and r['ci'][0]>.5,
                          high=high[group+'-H0']['rate']>.5,external=m['delta']>0,
                          risk=m['wdl'][2]<=.02)
    pick=next((k for k in superior+list(gates) if all(gates[k].values())),None)
    return dict(gates=gates,superior=superior,trial=pick)
