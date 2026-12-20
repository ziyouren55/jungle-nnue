"""Standard-library offline check for the C25 review archive."""
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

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
    dev=set()
    seen=set()
    accepted=Counter()
    expected={k:[] for k in ['dev','all']+[f'self-{s}' for s in cfg['seeds']]}
    nroots=0
    stream=rows('collection.jsonl')
    ledger=iter(read('admission.json'))
    for split,scope in [('dev',dev),('train',seen)]:
        for seed,moves in book[split]:
            if accepted[split]==profile[split]:
                break
            k=str(seed)
            group={}
            entries=[]
            for name in (['dev'] if split=='dev' else list(expected)[1:]):
                x=next(stream)
                entry=next(ledger)
                entries.append(entry)
                need(x['family']==entry['family']==k and x['source']==entry['source']==name,'identity')
                x['moves']=decode(x['moves'])
                need(x['moves'][:16]==decode(moves) and x['nodes']==8192,'generation')
                x['turns']=[dict(move=m,side=s,v=v,kind=t,depth=d,nodes=n) for m,s,v,t,d,n in x['turns']]
                roots,_=pool(x)
                filtered=[r for r in roots if r['key'] not in scope]
                reason=('imbalance' if x['reject'] else 'protected_root' if any(
                    (r['ply']>16 and r['key'] in protected) or (split=='train' and r['key'] in dev)
                    for r in roots) else 'too_few' if len(filtered)<16 else 'accepted')
                need(reason==entry['reason'] and len(filtered)==entry['eligible'],'admission '+k)
                group[name]=filtered
            ok=all(e['reason']=='accepted' for e in entries)
            need(all(e['accepted']==ok for e in entries),'joint filter')
            if not ok:
                continue
            accepted[split]+=1
            for name,filtered in group.items():
                scope.update(r['key'] for r in filtered)
                nroots+=len(filtered)
                seq=slots(filtered,split)[0]
                expected[name].extend([[k,i,r['ply'],r['id'],r['q'],r['z'],r['quiet']] for i,r in enumerate(seq)])
    need(next(stream,None) is None and next(ledger,None) is None,'extra game')
    need(not dev & seen and all(accepted[k]==profile[k] for k in ('dev','train')),'isolation')
    for name,idx in expected.items():
        need(idx==list(rows(name+'.jsonl')),name)
    a=expected['all']
    for group in cfg['lambda']:
        for seed in cfg['seeds']:
            key=f'{group}-{seed}'
            meta=read(f'fit/{key}/result.json')
            params=read(f'fit/{key}/config.json')
            seq=order(len(a),seed)
            need(params['shuffle']==fingerprint(seq) and params['steps']==profile['train'] and
                 params['lam']==cfg['lambda'][group] and params['seed']==seed,'training')
            source='all' if group=='C' else 'self-'+str(seed)
            samples=expected[source]
            need(params['initial']==read('parents.json')[str(seed)],'initial weights')
            need(params['index']==read('indices.json')[source],'training source')
            losses=[]
            for i,row in zip(seq[:16],meta['examples'],strict=True):
                need(samples[i][3:6]==[row['id'],row['q'],row['z']],'slot')
                w,l,d=row['wld']
                y=row['q']*params['lam']+row['z']*(1-params['lam'])
                losses.append(abs(w+.5*d-y)**2.5)
            need(abs(mean(losses)-meta['examples'][0]['batch_loss'])<1e-6,'loss')
    matches={}
    def dist(vs):
        rng=random.Random(cfg['bootstrap_seed'])
        n=len(vs)
        boot=sorted(sum(rng.choices(vs,k=n))/n for _ in range(cfg['bootstrap_count']))
        def q(t):
            i=(len(boot)-1)*t
            return boot[int(i)]+(i-int(i))*(boot[int(i)+1]-boot[int(i)])
        return [q(.025),q(.975)],[q(.025/3),q(1-.025/3)]
    for tier in ('main','standard','external'):
        ext=tier=='external'
        scored=read(tier+'-scores.json')
        ids=[str(z[0]) for z in book[tier]]
        need(len(ids)==profile[tier],'size')
        table=list(csv.DictReader(Path(tier+'.csv').read_text().splitlines()))
        data={}
        for x,y in zip(rows(tier+'.jsonl'),table,strict=True):
            k=x['family']
            split,g=owned[k]
            key=x['pair'],k,x['seed'],x['side']
            need(split==tier and key not in data and key==(y['pair'],y['family'],int(y['seed']),int(y['side']))
                 and x['nodes']==cfg[tier+'_nodes'],'schedule')
            ms=decode(x['moves'])
            need(ms[:16]==[m.to_list() for m in g.moves],'prefix')
            h=Game(g.position)
            for xy in ms[16:]:
                h.push(Move(*xy))
            end=adjudicate(h.position)
            need(end and end.to_dict()==x['end'] and outcome(end.winner,x['side'])==x['result']==y['result'],'adjudication')
            data[key]='LDW'.index(x['result'])/2
        means={}
        pairs=['H0-Misty']+[a+'-Misty' for a in cfg['external_arms']] if ext else cfg['pairs']
        need(len(data)==len(ids)*(18 if ext else 24),'complete schedule')
        for p in pairs:
            seeds=[0] if p=='H0-Misty' else cfg['seeds']
            vs=[data[p,k,s,c] for k in ids for s in seeds for c in (-1,1)]
            w=len(seeds)*2
            means[p]=[mean(vs[i:i+w]) for i in range(0,len(vs),w)]
            r=scored['scores'][p]
            need([vs.count(x) for x in (1,.5,0)]==r['wdl'] and mean(vs)==r['rate'] and
                 dist(means[p])==(r['ci'],r['adjusted']),'family scores')
            for s in seeds:
                need(mean(data[p,k,s,c] for k in ids for c in (-1,1))==r['seed'][str(s)],'seed')
        for key,r in scored['diffs'].items():
            p,b=key.split('/')
            delta=[u-v for u,v in zip(means[p],means[b])]
            pairs=Counter('LDW'[int(2*data[b,k,0 if b=='H0-Misty' else s,c])]+'LDW'[int(2*data[p,k,s,c])]
                          for k in ids for s in cfg['seeds'] for c in (-1,1))
            need(mean(delta)==r['delta'] and dist(delta)==(r['ci'],r['adjusted']) and
                 pairs==Counter(r['matrix']),'paired comparison')
        matches[tier]=len(data)
    return dict(accepted=accepted,roots=nroots,models=4,matches=matches)


if __name__=='__main__':
    print(json.dumps(verify()))
