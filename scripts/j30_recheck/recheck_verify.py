"""Independent replay of W controls and two one-decision policies."""
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
from cycle_verify import choose,interval,read,games,game,need,fingerprint


def compute(d):
    seal=read(d/'freeze.json')
    tag=fingerprint(seal)
    n=seal['n']
    rec=list(games(d/'original.jsonl'))
    need(len(rec)==896 and choose(rec)[:n]==seal['roots'] and 48<=n<=192 and n%16==0,'roots')
    old={x['key']:x for x in rec}
    moves=read(d/'root-moves.json')
    need(len(moves)==n,'moves')
    branches={}
    for x in games(d/'branches.jsonl'):
        i,a=x['index'],x['arm']
        root=seal['roots'][i]
        j=root['root']
        ref=old[root['key']]
        need((i,a) not in branches and x['key']==fingerprint([tag,i,a]),'job')
        need(x['side']==root['side'] and x['moves'][:2*j]==ref['moves'][:2*j],'prefix')
        g=game(x)
        need(g.moves[j].to_list()==moves[i][a]['move'],'intervention')
        if a=='W':
            need(x['moves']==ref['moves'],'control')
        branches[i,a]=x
    results={a:[] for a in ('W','T1','U1')}
    count=Counter()
    expected=set()
    for i,r in enumerate(seal['roots']):
        ref=old[r['key']]
        g=game(ref)
        orig=g.moves[r['root']].to_list()
        need(orig==moves[i]['W']['move'],'original')
        if moves[i]['T1']['move']==moves[i]['U1']['move']!=orig:
            need(branches[i,'T1']['moves']==branches[i,'U1']['moves'],'same response')
        for a in results:
            t=moves[i][a]
            need(t['pv'][0]==t['move'] and 0<t['nodes']<=21194 and t['depth']>0,'search')
            if t['move']!=orig:
                count[a]+=1
                expected.update(((i,a),(i,'W')))
                results[a].append(branches[i,a]['result'])
            else:
                results[a].append(ref['result'])
    need(expected==set(branches),'missing')
    scores={a:np.array(['LDW'.index(r)/2 for r in rs]) for a,rs in results.items()}
    summary={}
    for a,v in scores.items():
        summary[a]=dict(wdl=[results[a].count(k) for k in 'WDL'],changed=count[a],score=float(v.mean()),
                        vs_W=interval(v-scores['W']),by_line=(v-scores['W']).reshape(-1,2,2).mean(axis=(0,2)).tolist(),
                        transitions=dict(Counter(x+y for x,y in zip(results['W'],results[a]))))
    return dict(n=n,physical=len(branches),arms=summary,paired=interval(scores['T1']-scores['U1']))


if __name__=='__main__':
    d=Path('.')
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        need(hashlib.sha256((d/p).read_bytes()).hexdigest()==h,p)
    r=compute(d)
    need(r==read(d/'scores.json'),'score')
    print(json.dumps(dict(passed=True,roots=r['n'],continuations=r['physical'])))
