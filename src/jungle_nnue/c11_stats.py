"""Paired colour and seed estimates from score CSVs, independent of the trainer."""
from collections import defaultdict,Counter
import csv
import numpy as np

def estimate(values,indices):
    values=np.asarray(values,dtype=float)
    avg=values[indices].mean(axis=1)
    q=np.quantile(avg,[.0125,.025,.975,.9875])
    return dict(mean=float(values.mean()),ci95=[float(q[1]),float(q[2])],
                ci975=[float(q[0]),float(q[3])],by_family=values.tolist())

def analyze(path,seed=73411,draws=20000,opponent='Misty-D4'):
    results=defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            if int(r['included'])!=1:continue
            key=(int(r['opening_seed']),r['color_left'])
            pair=r['pairing']
            assert key not in results[pair]
            point=float(r['score_left'])
            assert point=={'W':1,'D':.5,'L':0}[r['wdl']]
            results[pair][key]=point
    ref=set(next(iter(results.values())))
    families=sorted({x for x,c in ref})
    assert len(ref)==len(families)*2 and all(set(v)==ref for v in results.values())
    ids=np.random.default_rng(seed).integers(len(families),size=(draws,len(families)))
    scores={}
    groups={}
    for pair,v in results.items():
        x=np.array([(v[k,'black']+v[k,'white'])/2 for k in families])
        groups[pair]=x
        scores[pair]=dict(**estimate(x,ids),wins=list(v.values()).count(1),draws=list(v.values()).count(.5),
                          losses=list(v.values()).count(0))
    misty={k.split('/')[0]:v for k,v in groups.items() if k.endswith('/'+opponent)}
    paired={a+'/'+b:estimate(x-y,ids) for a,x in misty.items() for b,y in misty.items() if a!=b}
    return dict(families=families,repetitions=draws,stats_seed=seed,pairs=scores,paired=paired)

def primary(report):
    n=len(report['families'])
    assert n==48
    ix=np.random.default_rng(report['stats_seed']).integers(n,size=(report['repetitions'],n))
    out={}
    for name,match in [('H1','MC-{0}/S-{0}'),('H2','TD8-{0}/MC-{0}')]:
        arms={str(k):report['pairs'][match.format(k)] for k in (1729,1730)}
        effects=np.array([r['by_family'] for r in arms.values()])-.5
        joint=estimate(effects.mean(axis=0),ix)
        out[name]=dict(arms=arms,effects={k:v['mean']-.5 for k,v in arms.items()},joint=joint,
            supported=bool((effects.mean(axis=1)>0).all() and joint['ci975'][0]>0),
            unstable=bool((effects.mean(axis=1)>0).sum()==1 or joint['ci95'][0]<=0<=joint['ci95'][1]))
    return out

def decisions(report,primary_tests,guards):
    results={}
    for model in ('MC','TD8'):
        checks={}
        for seed in (1729,1730):
            name=f'{model}-{seed}'
            s=f'S-{seed}'
            h=report['pairs'][name+'/H0']
            ctrl=report['pairs'][name+'/'+s]
            ext=[report['paired'][name+'/'+other] for other in ('H0',s)]
            checks[seed]=dict(h0=h['mean']>=.55 and h['ci95'][0]>.50,supervision=ctrl['ci95'][0]>.5,
                              external=all(x['mean']>=0 and x['ci95'][0]>-.05 for x in ext),
                              tactics=guards[name] and guards['H0'])
        results[model]=dict(checks=checks,engineering=all(all(v.values()) for v in checks.values()),
                            mechanism=primary_tests['H1' if model=='MC' else 'H2']['supported'])
    eligible=[m for m,r in results.items() if r['engineering']]
    return dict(models=results,official='H0',recommendation='eligible_for_owner_review' if eligible else 'retain_H0',
                review_order=eligible,td_increment=primary_tests['H2']['supported'])
