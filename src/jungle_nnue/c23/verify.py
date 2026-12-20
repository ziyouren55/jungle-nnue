"""Standard-library offline check for the C23 review archive."""
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from paired_score import summarize
from jungle_nnue.c23.logic import (slots, pool, family, opening, replay, outcome, order, fingerprint,
                                     need, digest, Game, Move, initial_position, adjudicate)


def read(name):
    return json.loads(Path(name).read_text())


def rows(name):
    with Path(name).open() as h:
        yield from (json.loads(x) for x in h)


def decode(text):
    return [[ord(a)-33,ord(b)-33] for a,b in zip(text[::2],text[1::2],strict=True)]


def verify():
    for line in Path('checksums.sha256').read_text().splitlines():
        h,k=line.split('  ',1)
        need(digest(Path(k).read_bytes())==h,k)
    cfg=read('protocol.json')
    freeze=read('freeze.json')
    profile=freeze['profile']
    need(cfg==freeze['protocol'],'protocol')
    book=read('openings.json')
    owned={}
    protected=set(read('historical-hits.json'))
    for split,seq in book.items():
        prev=-1
        for seed,moves in seq:
            need(prev<seed and str(seed) not in owned,'seed')
            prev=seed
            g=opening(seed)
            need([m.to_list() for m in g.moves]==decode(moves),'opening')
            keys={family(p) for p in g.positions[9:]}
            need(not (keys & protected),'opening collision')
            protected.update(keys)
            owned[str(seed)]=split,g
    for v in rows('pilot.jsonl'):
        g=Game(initial_position())
        for xy in decode(v):
            g.push(Move(*xy))
        protected.update(family(p) for p in g.positions[16:])
    shared=set()
    dev=set()
    seen=set()
    accepted=Counter()
    expected={k:[] for k in ['dev','all','quiet_preferred']}
    nroots=0
    attempts=Counter()
    for x in rows('collection.jsonl'):
        k=x['family']
        split,g=owned[k]
        need(split in ('train','dev') and str(book[split][attempts[split]][0])==k,'collection order')
        attempts[split]+=1
        need(split=='train' or not accepted['train'],'dev priority')
        x['moves']=decode(x['moves'])
        need(x['moves'][:16]==[m.to_list() for m in g.moves] and x['nodes']==8192,'generation')
        x['turns']=[dict(move=m,side=s,v=v,kind=t,depth=d,nodes=n) for m,s,v,t,d,n in x['turns']]
        roots,_=pool(x)
        scope=dev if split=='dev' else seen
        filtered=[r for r in roots if r['key'] not in scope]
        reason=('imbalance' if x['reject'] else 'protected_root' if any(
            (r['ply']>16 and r['key'] in protected) or (split=='train' and r['key'] in dev)
            for r in roots) else 'too_few' if len(filtered)<16 else 'accepted')
        need(reason==x['admission'],'admission '+k)
        if reason!='accepted':
            continue
        accepted[split]+=1
        nroots+=len(filtered)
        scope.update(r['key'] for r in filtered)
        a,b=slots(filtered,split)
        for name,seq in ([('dev',a)] if split=='dev' else [('all',a),('quiet_preferred',b)]):
            expected[name].extend([[k,i,r['ply'],r['id'],r['q'],r['z'],r['quiet']] for i,r in enumerate(seq)])
    need(not dev & seen and all(accepted[k]==profile[k] for k in ('dev','train')),'isolation')
    for name,idx in expected.items():
        need(idx==list(rows(name+'.jsonl')),name)
    a,b=expected['all'],expected['quiet_preferred']
    replaced=sum(x!=y for x,y in zip(a,b))
    need(replaced==read('data.json')['replacements'],'replacement count')
    for group in cfg['lambda']:
        for seed in cfg['seeds']:
            key=f'{group}-{seed}'
            meta=read(f'fit/{key}/result.json')
            params=read(f'fit/{key}/config.json')
            seq=order(len(a),seed)
            need(params['shuffle']==fingerprint(seq) and params['steps']==profile['train'] and
                 params['lam']==cfg['lambda'][group] and params['seed']==seed,'training')
            samples=b if group=='R4' else a
            losses=[]
            for i,row in zip(seq[:16],meta['examples'],strict=True):
                need(samples[i][3:6]==[row['id'],row['q'],row['z']],'slot')
                w,l,d=row['wld']
                y=row['q']*params['lam']+row['z']*(1-params['lam'])
                losses.append(abs(w+.5*d-y)**2.5)
            need(abs(mean(losses)-meta['examples'][0]['batch_loss'])<1e-6,'loss')
    matches={}
    for tier in ['main','standard']:
        if not Path(tier+'.csv').exists():
            continue
        ids=Path(tier+'_families.txt').read_text().splitlines()
        n=profile['match'] if tier=='main' else 64
        need(ids==[str(x[0]) for x in book[tier][:n]],'schedule')
        scores=list(csv.DictReader(Path(tier+'.csv').read_text().splitlines()))
        pairs=cfg['must_play']+(cfg['secondary'] if tier=='main' and profile['id']!='S-core' else [])
        need(len(scores)==4*n*len(pairs),'match count')
        for x,y in zip(rows(tier+'.jsonl'),scores,strict=True):
            k=x['family']
            split,g=owned[k]
            need(split==tier and k==y['family'] and x['pair']==y['pair'] and x['side']==int(y['side'])
                 and x['seed']==int(y['seed']) and x['nodes']==(3072 if tier=='main' else 21194),'schedule binding')
            ms=decode(x['moves'])
            need(ms[:16]==[m.to_list() for m in g.moves],'paired opening')
            h=Game(g.position)
            for xy in ms[16:]:
                h.push(Move(*xy))
            end=adjudicate(h.position)
            need(end and end.to_dict()==x['end'] and outcome(end.winner,x['side'])==y['result'],'adjudication')
        for pair in pairs:
            score=summarize(scores,pair,ids,10000)
            need(json.loads(json.dumps(score))==read(tier+'-scores.json')[pair],pair)
            matches[tier+' '+pair]=score['score']
        values={(r['pair'],r['family'],int(r['seed']),int(r['side'])):'LDW'.index(r['result'])/2 for r in scores}
        tr=Counter()
        diffs=[]
        for fid in ids:
            ds=[]
            for seed in cfg['seeds']:
                for side in (1,-1):
                    u,v=[values[p,fid,seed,side] for p in ('R3-H0','R4-H0')]
                    tr['LDW'[int(u*2)]+'LDW'[int(v*2)]]+=1
                    ds.append(v-u)
            diffs.append(mean(ds))
        rng=random.Random(230023)
        boot=sorted(mean(rng.choices(diffs,k=n)) for _ in range(10000))
        comparison=read(tier+'-comparison.json')
        need(all(tr[k]==v for k,v in comparison['matrix'].items()) and mean(diffs)==comparison['delta'],'paired')
        for p,v in zip([.025,.975],comparison['ci95']):
            i=(len(boot)-1)*p
            need(abs(v-boot[int(i)]-(i-int(i))*(boot[int(i)+1]-boot[int(i)]))<1e-12,'CI')
    return dict(accepted=accepted,roots=nroots,replaced=replaced,scores=matches)


if __name__=='__main__':
    print(json.dumps(verify()))
