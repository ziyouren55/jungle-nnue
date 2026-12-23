"""Review bundle verification. Requires only Python 3 and NumPy."""
import csv
import json
import hashlib
import math
import sys
from pathlib import Path
from collections import Counter
import numpy as np


def need(value,name):
    if not value:
        raise ValueError(name)


def interval(rows,ids,stage):
    results={i:{} for i in ids}
    need(len(results)==len(ids)==(512 if stage=='fixed' else 256),'family count')
    for r in rows:
        f=r['family']
        cell=int(r['seed']),int(r['q_side'])
        need(r['stage']==stage and r['status']=='ok' and f in results and cell not in results[f],'cell')
        results[f][cell]={'W':1.,'L':0.,'D':.5}[r['result']]
    cells=[(s,q) for s in (2521,2522) for q in (1,-1)]
    need(all(set(x)==set(cells) for x in results.values()),'incomplete family')
    matrix=np.array([[results[i][k] for k in cells] for i in ids])
    z=np.sum(matrix,axis=1)/4
    rng=np.random.default_rng(302355)
    means=np.concatenate([z[rng.integers(0,len(ids),(200,len(ids)))].sum(axis=1)/len(ids) for _ in range(100)])
    ci=np.percentile(means,[2.5,97.5]).tolist()
    verdict='descriptive'
    if stage=='fixed':
        verdict=('degenerate_review' if np.ptp(z)==0 else 'passes_pooled_margin' if ci[0]>.48
                 else 'below_margin' if ci[1]<.48 else 'inconclusive')
    return dict(score=float(z.mean()),ci95=ci,strength_only=verdict,
                WDL=[sum(r['result']==x for r in rows) for x in 'WDL'],
                by_seed={str(s):float(matrix[:,i:i+2].mean()) for s,i in ((2521,0),(2522,2))},
                by_q_side={str(s):float(matrix[:,i::2].mean()) for s,i in ((1,0),(-1,1))})


def audit(folder):
    def load(name):
        return json.loads((folder/name).read_bytes())
    def rows(name):
        with (folder/name).open(newline='') as f:
            return list(csv.DictReader(f))
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        h,k=line.split('  ',1)
        need(hashlib.sha256((folder/k).read_bytes()).hexdigest()==h,k)
    out={}
    book=load('protocol/openings.json')
    import gzip
    import statistics
    plan=load('protocol/plan.json')
    compressed=(folder/'protocol/book.json.gz').read_bytes()
    need(hashlib.sha256(compressed).hexdigest()==plan['book'],'opening file')
    frozen=json.loads(gzip.decompress(compressed))
    for tag,group in book.items():
        need(group==[dict(id=r['family'],prefix=r['prefix'],seed=r['seed']) for r in frozen['queues'][tag]],'opening list')
    speed=load('speed/direct.json')
    blocks=load('speed/direct-blocks.json')
    sched=load('protocol/direct-plan.json')
    need(sched['run']==plan['run_id'] and sched['jobs']==[r['job'] for r in blocks] and len(blocks)==36,'timing roster')
    elapsed=Counter()
    for r in blocks:
        j=r['job']
        need([g['mode'] for g in r['runs']]==j['order'],'timing order')
        for g in r['runs']:
            lanes=g['lanes']
            need(len(lanes)==12 and sorted(x[0] for l in lanes for x in l['rows'])==sorted(j['indices']),'timed roots')
            elapsed[j['seed'],j['rep'],g['mode']]+=max(x['end'] for x in lanes)-min(x['start'] for x in lanes)
    for s in (2521,2522):
        ratios=[elapsed[s,r,'B']/elapsed[s,r,'LOCAL'] for r in (1,2,3)]
        need(ratios==speed['ratios'][str(s)] and statistics.median(ratios)==speed['medians'][str(s)],'speed')
    out['direct']=speed['medians']
    for stage in ('fixed','clock'):
        ids=(folder/'matches'/(stage+'.ids')).read_text().splitlines()
        tab=rows('matches/'+stage+'.csv')
        need(ids==[x['id'] for x in book[stage]],'ids vs frozen')
        got=interval(tab,ids,stage)
        pairs=rows('matches/'+stage+'-pairs.csv')
        need(len(pairs)==len(ids)*2 and sum(float(x['net_local_points']) for x in pairs)==
             (got['score']-.5)*len(tab),'net match scores')
        gold=load('matches/'+stage+'-result.json')
        for k,v in got.items():
            need(gold[k]==v,stage+' '+k)
        out[stage]=got
    stats=load('selfplay/summary.json')
    data=rows('selfplay/decisions.csv')
    rate={}
    for m in ('B','LOCAL'):
        unique=[]
        for rep in (1,2):
            z=[x for x in data if x['mode']==m and int(x['round'])==rep]
            need(len(z)==256 and len({x['family'] for x in z})==256,'pilot IDs')
            unique.append([(x['family'],int(x['accepted']),x['hash1'],x['hash2']) for x in z])
        need(unique[0]==unique[1] and [x[0] for x in unique[0]]==[x['id'] for x in book['pilot']],'pilot repeats')
        accepted=sum(x[1] for x in unique[0])
        need(accepted==stats[m]['unique_accepted'],'accepted')
        secs=sum(x['seconds'] for x in stats[m]['rounds'])
        rate[m]=7200*accepted/secs
        need(math.isclose(rate[m],stats[m]['families_h'],rel_tol=1e-12),'rate')
    out['acceptance_speed_ratio']=rate['LOCAL']/rate['B'] if rate['B'] else None
    need(out['acceptance_speed_ratio']==stats['ratio'],'throughput')
    sample=rows('correctness/holdout.csv')
    err=load('correctness/summary.json')
    for line in ('2521','2522'):
        xs=[r for r in sample if r['seed']==line]
        a=err['lines'][line]
        need(len(xs)==a['available'] and len(xs)+a['missing']==768,'anchors')
        need(all(x['sim_hash']==x['local_hash'] for x in xs),'sim')
        need(sum(int(x['move']) for x in xs)==a['changes']['move'],'first move')
        need(math.isclose(float(np.quantile([float(x['static_dq']) for x in xs],.95)),a['static_dq']['p95']),
             'static P95')
    return out


if __name__=='__main__':
    print(json.dumps(audit(Path(__file__).resolve().parent),indent=2))

