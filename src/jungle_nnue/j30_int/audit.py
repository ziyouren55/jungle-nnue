"""Offline recheck for an extracted J30-INT archive, Python standard library only."""
from collections import defaultdict
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import statistics


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


def audit(root):
    def rows(name):
        with (root/name).open(newline='',encoding='utf-8') as f:
            yield from csv.DictReader(f)
    def doc(path):
        return json.loads((root/path).read_bytes())
    sums=(root/'SHA256SUMS').read_text().splitlines()
    manifest={line[66:]:line[:64] for line in sums}
    require(len(sums)==len(manifest),'repeated path')
    for name,digest in manifest.items():
        require(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name)
    plan=doc('protocol/schedule.json')
    jobs={x['key']:x for x in plan['jobs']}
    env=doc('speed/environment.json')
    baseline=json.loads(gzip.decompress((root/'protocol/reference.json.gz').read_bytes()))['roots']
    groups=defaultdict(dict)
    totals=defaultdict(float)
    marks=set()
    oracle={}
    for r in rows('speed/roots.csv'):
        l,n,w,k,b,m=(r[x] for x in ['label','cap','width','rep','block','mode'])
        key=f'{l}-{n}-w{w}-r{k}-b{b}'
        task=jobs[key]
        j=int(r['index'])
        require(task['order'][int(r['sequence'])-1]==m and j in task['indices'],'queue')
        block=groups[key,m]
        require(j not in block,'repeated root')
        block[j]=r
        if (l,n) not in oracle:
            oracle[l,n]=doc(f'correctness/{l}-{n}-oracle.json')['rows']
        target=(baseline[j]['signatures'][l][n] if m=='B'
                else oracle[l,n][j]['semantic_sha256'])
        require(r['signature']==target,'root signature')
    for r in rows('speed/blocks.csv'):
        l,n,w,k,b,m=(r[x] for x in ['label','cap','width','rep','block','mode'])
        key=f'{l}-{n}-w{w}-r{k}-b{b}'
        require((key,m) not in marks,'duplicate block')
        marks.add((key,m))
        block=groups[key,m]
        require(set(block)==set(jobs[key]['indices']) and len(block)==24,'root coverage')
        for dst,src in [('nodes','nodes'),('evaluations','evals')]:
            require(sum(int(x[src]) for x in block.values())==int(r[dst]),dst)
        lanes=env[key+'-'+m]['lanes']
        wall=max(x['end'] for x in lanes)-min(x['start'] for x in lanes)
        require(float(r['wall'])==wall and wall>0,'wall')
        totals[l,n,w,k,m]+=wall
    require(len(marks)==len(groups)==432 and len(jobs)==144 and len(totals)==72,'job coverage')
    pairs=defaultdict(list)
    for (l,n,w,k,m),s in totals.items():
        pairs[l,w,m].append(totals[l,n,w,k,'B']/s)
    require(all(len(v)==3 for v in pairs.values()) and len(pairs)==24,'round coverage')
    for r in rows('speed/medians.csv'):
        val=statistics.median(pairs[r['label'],r['width'],r['mode']])
        require(math.isclose(val,float(r['ratio']),rel_tol=1e-12),'median ratio')
    scores={m:math.sqrt(math.prod(statistics.median(pairs[l,'12',m]) for l in ('G1-2521','G1-2522')))
            for m in ('FULL','DELTA')}
    selected='FULL' if scores['DELTA']<=scores['FULL']*1.03 else 'DELTA'
    lock=doc('protocol/selection.json')
    require(selected==lock['choice'] and all(math.isclose(scores[m],lock['score'][m],rel_tol=1e-12)
                                            for m in scores),'decision')
    require(sum(1 for _ in rows('correctness/cancellation.csv'))==108,'interruptions')
    pairs_checked=0
    for r in rows('correctness/signatures.csv'):
        l,n,j=r['label'],r['cap'],int(r['index'])
        require(r['baseline']==baseline[j]['signatures'][l][n],'B gate')
        keys=[k for k in r if k.startswith('sem_')]
        require(len(keys)==7 and all(r[k]==oracle[l,n][j]['semantic_sha256'] for k in keys),'SIM gate')
        pairs_checked+=1
    require(pairs_checked==936,'gate size')
    return dict(files=len(manifest),comparisons=pairs_checked,searches=24*len(marks),scores=scores,choice=selected)


if __name__=='__main__':
    print(audit(Path(__file__).resolve().parent))

