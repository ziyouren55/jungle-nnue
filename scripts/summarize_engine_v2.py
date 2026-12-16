"""Summarize verified V2 matched opening families. Run from the project root."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import numpy as np

base = Path('artifacts/runs/engine-search/v2-baseline-v1')
read = lambda path: json.loads((base/path).read_text())
protocol = read('protocol.json')
identity = sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
pairs = [('simd','misty'),('e0','misty'),('simd','e0')]


def summarize():
    samples = defaultdict(list)
    reasons = defaultdict(Counter)
    moves = defaultdict(list)
    families = read('accepted.json')
    games = []
    files = sorted(base.glob('game-*.json'))
    assert read('status.json')['state']=='completed' and len(files)%6==0
    assert families == [k for k in range(len(files)//6) if not any(
        read(f'game-{i:03}.json')['data']['overlap'] for i in range(k*6,k*6+6))]
    assert len(families)==protocol['config']['families']
    for k in families:
        for j,(a,b) in enumerate(pairs):
            pair = a+'-'+b
            scores = {}
            for i in (k*6+j*2,k*6+j*2+1):
                rec = read(f'game-{i:03}.json')
                item = rec['data']
                assert rec['sha256']==sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()
                assert item['run']==identity and item['id']==i and sorted(item['sides'])==sorted((a,b))
                side = 1 if item['sides'][0]==a else -1
                result = item['log']['result']
                scores[side] = (1+side*result['winner'])/2
                reasons[pair][result['reason']]+=1
                games.append(dict(id=i, family=k, pair=pair, side=side, score=scores[side],
                                  decisions=len(item['turns']), sha256=rec['sha256']))
                for t in item['turns']:
                    r=t['result']
                    moves[pair+'/'+t['actor']].append((r['nodes'], r['seconds'],
                        r['completed_depth'],t.get('elapsed',r['seconds'])))
            samples[pair].append([scores[1],scores[-1]])
    indices = np.random.default_rng(74150).integers(0,len(families),(20000,len(families)))
    def estimate(x):
        v=x.mean(axis=1)
        return dict(mean=float(v.mean()),ci95=np.quantile(v[indices].mean(axis=1),[.025,.975]).tolist())
    match = {}
    for key,rows in samples.items():
        x=np.array(rows)
        match[key]=dict(**estimate(x),wdl=[int(np.sum(x==s)) for s in (1,.5,0)],
                        black_white=x.mean(axis=0).tolist(), reasons=dict(reasons[key]))
    delta=np.array(samples['simd-misty'])-np.array(samples['e0-misty'])
    timing = {}
    for key,rows in moves.items():
        n,s,d,e=zip(*rows)
        timing[key]=dict(turns=len(n),nodes=mean(n),depth=mean(d),nps=sum(n)/sum(s),
                         search_ms=1000*mean(s),elapsed_ms=1000*mean(e))
    return dict(identity=identity,raw=len(files),accepted=families,match=match,
                delta=estimate(delta),family_sign=[int((np.sign(delta.sum(axis=1))==i).sum())
                for i in (1,0,-1)],timing=timing,games=games)


if __name__=='__main__':
    print(json.dumps(summarize(),indent=2,allow_nan=False))
