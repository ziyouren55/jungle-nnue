"""Offline Python 3.11 + NumPy verification, independent of paired_score.py."""
import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np
from jungle_nnue.c23.logic import opening,need,digest,order,fingerprint,family
from jungle_nnue.c26.cycles import game,decode,diagnose


def read(p):
    return json.loads(Path(p).read_bytes())


def lines(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def close(x,y):
    need(abs(float(x)-float(y))<1e-12,(x,y))


def training(cfg):
    for s,ref in cfg['sources'].items():
        path=Path('self-'+s+'.jsonl')
        need(digest(path.read_bytes())==ref['review_jsonl'],'sample file')
        rows=lines(path)
        ids=order(len(rows),int(s))
        need(len(rows)==16384 and fingerprint(ids)==ref['shuffle'],'order')
        for arm,lam in [('A',1),('B',.5)]:
            folder=Path('fit')/(arm+'-'+s)
            c=read(folder/'config.json')
            r=read(folder/'result.json')
            need(c['initial']==ref['initial'] and c['index']==ref['index'] and c['shuffle']==ref['shuffle']
                 and c['lam']==lam and c['dev']==cfg['dev'] and c['adam']==cfg['adam'] and c['steps']==1024
                 and r['key']==fingerprint(c) and r['probes']>=262 and r['errors'][0]<1e-5 and max(r['errors'][1:])<1e-12,'training')
            need(arm=='B' or r['weights']==ref['A_weights'],'A mismatch')
            losses=[]
            for j,x,y in zip(ids[:16],r['examples'],read(folder/'first.json'),strict=True):
                need(rows[j][3:6]==[x['id'],x['q'],x['z']],'first batch')
                goal=lam*x['q']+(1-lam)*x['z']
                close(goal,y['target'])
                w,l,d=x['wld']
                losses.append(abs(w+.5*d-goal)**2.5)
                close(losses[-1],y['loss'])
            need(abs(mean(losses)-r['first_loss'])<1e-6,'loss')


def verify():
    for row in Path('SHA256SUMS').read_text().splitlines():
        h,k=row.split('  ',1)
        need(digest(Path(k).read_bytes())==h,k)
    cfg=read('protocol.json')
    book=read('schedule.json')
    state=read('STATE.json')
    need(state['status']=='COMPLETE' and state['freeze_sha256']==digest(Path('freeze.json').read_bytes()),'freeze')
    for k,h in read('freeze.json')['digests'].items():
        if k!='queues.gz':
            need(digest(Path(k).read_bytes())==h,k)
    training(cfg)
    N=book['N']
    need(N in [384,256,128] and len(book['external'])==N and len(book['internal'])==128,'size')
    openings=read('openings.json')
    protected=set()
    prefixes={}
    for name in ('external','internal'):
        need([x['seed'] for x in openings[name]]==book[name]==sorted(book[name]),'ids')
        for x in openings[name]:
            g=opening(x['seed'])
            k=str(x['seed'])
            keys=[family(p) for p in g.positions[9:]]
            need(k not in prefixes and keys==x['keys'] and not protected.intersection(keys),'opening overlap')
            protected.update(keys)
            prefixes[k]=[m.to_list() for m in g.moves]
            need(prefixes[k]==x['moves'],'opening')
    scores=read('scores.json')
    actual={}
    total=0
    unique=set()
    for tier in ('external','main','standard'):
        ext=tier=='external'
        ids=book['external' if ext else 'internal']
        data={}
        records=lines(tier+'.jsonl')
        for x,r in zip(records,csv.DictReader(Path(tier+'.csv').read_text().splitlines()),strict=True):
            need(all(str(x[k])==v for k,v in r.items()),'csv')
            k=x['family']
            job=dict(stage=tier,freeze=state['freeze_sha256'],seed=x['seed'],pair=x['pair'],side=x['side'],
                     nodes=cfg[tier+'_nodes'],family=k,prefix=prefixes[k])
            need(x['key']==fingerprint(job) and x['key'] not in unique and x['nodes']==job['nodes']
                 and decode(x['moves'])[:16]==job['prefix']==decode(x['prefix']),'task')
            unique.add(x['key'])
            if not ext:
                game(x)
            data[x['pair'],int(k),x['seed'],x['side']]=x['result']
        if ext:
            diag,records2=diagnose(records)
            need(diag==read('cycles.json') and records2==lines('loops.jsonl'),'cycle check')
        need(len(data)==len(records)==len(ids)*(14 if ext else 4),'schedule')
        total+=len(data)
        for arm in (['A','B','Mix','H0'] if ext else [tier]):
            label=arm+'-Misty' if ext else 'B-A'
            seeds=[0] if arm=='H0' else [2521,2522]
            values=np.array([[['LDW'.index(data[label,k,s,c]) for c in (-1,1)] for s in seeds] for k in ids])
            tally=scores['external'][arm] if ext else scores[tier]['BA']
            need(all(int((values==i).sum())==tally[v] for i,v in enumerate('LDW')),'WDL')
            close(values.mean()/2,tally['score'])
            actual[arm]=values
    def test(a,ref):
        y=a.reshape(len(a),-1).mean(axis=1)
        idx=np.random.default_rng(260026).integers(len(y),size=(10000,len(y)))
        sample=np.sort(y[idx].mean(axis=1))
        close(y.mean(),ref['point'])
        for k,q in [('lo',.025),('hi',.975)]:
            i=q*9999
            close(sample[int(i)]+(i-int(i))*(sample[int(i)+1]-sample[int(i)]),ref[k])
    for name in ['B-A','B-H0','Mix-H0','B-Mix','A-H0']:
        t=scores['contrasts'][name]
        b,a=[actual[k] for k in name.split('-')]
        test((b-a)/2,t['score'])
        for j,d in enumerate(t['seed_scores']):
            close(((b-a)[:,j]).mean()/2,d)
        for i,v in enumerate('LDW'):
            test((b==i)*1.-(a==i)*1.,t[v])
            for j,w in enumerate('LDW'):
                need(int(((a==i)&(b==j)).sum())==t['from_to'][v+w],'transitions')
        close(t['score']['point'],(t['W']['point']-t['L']['point'])/2)
    for k in ['main','standard']:
        test(actual[k]/2,scores[k]['paired'])
        for j,d in enumerate(scores[k]['by_seed']):
            close(actual[k][:,j].mean()/2,d)
    test((actual['standard']-actual['main'])/2,scores['high_minus_low'])
    q=scores['contrasts']['B-A']
    gates=dict(effect=q['score']['point']>=.02,positive=q['score']['lo']>0,seeds=min(q['seed_scores'])>0,
               wins=q['W']['point']>0,losses=q['L']['point']<=.02,H0=scores['contrasts']['B-H0']['score']['point']>0,
               internal=min(scores[k]['paired']['point'] for k in ('main','standard'))>=.47)
    eligible=all(gates.values())
    need(gates==scores['gates'] and eligible==scores['eligible_for_confirmation']==read('decision.json')['confirm'],'gates')
    return dict(games=total,models=4,checked_rows=32768,eligible=eligible)


if __name__=='__main__':
    print(json.dumps(verify()))
