"""Offline J28 verification from compact trajectories and frozen slots."""
import json
import csv
from pathlib import Path
from collections import Counter
import numpy as np
import streams
from jungle_nnue.c23.logic import (digest,fingerprint,need,family,Move,Game,initial_position,
    position_hash,probability,zscore,opening,outcome,adjudicate,order,legal_moves)
from jungle_nnue.engine.rules import _play_legal
from jungle_nnue.c26.cycles import decode,loops


def read(f):
    return json.loads(Path(f).read_bytes())


def lines(f):
    with Path(f).open() as h:
        for s in h:
            yield json.loads(s)


def play(text):
    g=Game(initial_position())
    for xy in decode(text):
        g.push(Move(*xy))
    return g


def verify_data():
    refs={}
    actual={}
    for name in ['D','W','U','T','p16','p32','p64']:
        for s in [2521,2522]:
            path=Path('slots')/f'{name}-{s}.jsonl'
            if not path.exists() and name.startswith('p') and read('c27.json')['status']!='COMPLETE':
                continue
            rows=list(lines(path))
            size=int(name[1:]) if name.startswith('p') else 64 if name=='D' else 16
            need(len(rows)==(1024*size if name.startswith('p') else 65536),'slot count')
            ids=[]
            for idx,(f,k,ply,h,q,z,src) in enumerate(rows):
                need(k==idx%size and 0<=q<=1 and z in (0,.5,1),'slot')
                if not name.startswith('p'):
                    key=(f,s,src,ply)
                    val=(h,q,z)
                    need(refs.setdefault(key,val)==val,'inconsistent row')
                ids.append((h,q,z))
            actual[name,s]=ids
    for s in [2521,2522]:
        diff=sum(x!=y for x,y in zip(actual['U',s],actual['T',s]))
        need(diff==read('contrast.json')[str(s)]['different'],'difference')
    for d in Path('models').iterdir():
        r=read(d/'result.json')
        a,seed=d.name.split('-')
        s=int(seed)
        name=('p16' if int(a[1:])<=4 else 'p32' if a=='B5' else 'p64') if a.startswith('B') else a
        cfg=read(Path('fit')/f'{name}-{seed}'/'config.json')
        need(r['key']==fingerprint(cfg) and cfg['initial']==read('protocol.json')['sources'][seed]['initial'],'training')
        if a=='B1':
            need(r['weights']==read('protocol.json')['sources'][seed]['B1_weights'],'B1')
        ids=actual[name,s]
        for i,h in enumerate(cfg['order']):
            need(fingerprint(order(len(ids),s+100000*i))==h,'shuffle')
        loss=0.
        for i,x in zip(order(len(ids),s)[:16],r['first'],strict=True):
            need(ids[i]==(x['id'],x['q'],x['z']),'batch')
            w,l,draw=x['p']
            loss+=abs(w+.5*draw-(x['q']+x['z'])/2)**2.5
        need(abs(loss/16-r['first'][0]['batch_loss'])<1e-6 and r['probes']>=262 and
             r['errors'][0]<1e-5 and max(r['errors'][1:])<1e-12,'loss and export')
    del actual
    games=Counter()
    main={}
    for tier in ('train','fork'):
        for x in lines(tier+'.jsonl'):
            g=play(x['moves'])
            f,s=x['family'],x['seed']
            if tier=='train':
                begin=16
                main[x['key']]=x['moves']
                need(x['moves'][:32]==openings[f],'train prefix')
                if x['reject']:
                    need(len(g.moves)==16 and abs(x['turns'][0][0])>.85,'imbalance')
                    continue
                src='main'
            else:
                begin=x['root']+1
                need(x['moves'][:2*(begin-1)]==main[x['source']][:2*(begin-1)],'fork prefix')
                if not x['forced']:
                    need(x['ranks'][-1]['failed'],'candidate failure')
                    continue
                pos=g.positions[begin-1]
                original=Move(*decode(main[x['source']][2*begin-2:2*begin])[0])
                opts=[m.to_list() for m in sorted(legal_moves(pos)) if m!=original and not adjudicate(_play_legal(pos,m))]
                need(opts==[r['move'] for r in x['ranks']],'options')
                for r in x['ranks']:
                    need(r['score']==1-probability(r['value'],r['kind']),'rank')
                need(g.moves[begin-1].to_list()==min(x['ranks'],key=lambda r:(-r['score'],r['move']))['move']==x['forced'],'forced')
                src=x['key']
            end=adjudicate(g.position)
            need(end and end.to_dict()==x['end'] and len(x['turns'])==len(g.moves)-begin,'trajectory')
            for j,(v,kind,n,depth) in enumerate(x['turns'],begin):
                q=probability(v,kind)
                need(0<n<=8192 and depth>0,'budget')
                item=refs.pop((f,s,src,j),None)
                if item:
                    p=g.positions[j]
                    need(item==(position_hash(p),q,zscore(p.side,end.winner)),'target')
            games[tier]+=1
    need(not refs,'missing training records')
    return games


def boot(data):
    a=np.array(data,dtype=float)
    n=len(a)
    ix=np.random.default_rng(300030).integers(0,n,(10000,n))
    v=a.reshape(n,-1).mean(axis=1)
    return [float(v.mean()),*np.quantile(v[ix].mean(axis=1),[.025,.975]).tolist()]


def replay_table(root,tier,ids,pairs,tag,nodes):
    ext=tier.endswith('external')
    table={}
    rows=[]
    cycle_counts={}
    for x,r in zip(lines(root+tier+'.jsonl'),csv.DictReader(Path(root+tier+'.csv').read_text().splitlines()),strict=True):
        need(all(str(x[k])==v for k,v in r.items()),'csv')
        f=x['family']
        job=dict(stage=tier,freeze=tag,seed=x['seed'],pair=x['pair'],side=x['side'],nodes=nodes,family=f,prefix=decode(openings[f]))
        need(x['moves'][:32]==openings[f] and fingerprint(job)==x['key'] and x['nodes']==nodes,'game key')
        g=play(x['moves'])
        end=adjudicate(g.position)
        need(end and end.to_dict()==x['end'] and outcome(end.winner,x['side'])==x['result'],'adjudication')
        key=x['pair'],int(f),x['seed'],x['side']
        need(key not in table,'duplicate')
        table[key]='LDW'.index(x['result'])/2
        if tier=='external':
            first,longest=loops(g)
            need(first==x['first'] and longest==x['longest'],'cycles')
    models={}
    for p in pairs:
        seeds=[0] if p=='H0-Misty' else [2521,2522]
        models[p.split('-')[0] if ext else p]=np.array([[[table[p,k,s,c] for c in [-1,1]] for s in seeds] for k in ids])
    need(sum(y.size for y in models.values())==len(table),'size')
    return models


def verify():
    global openings
    for row in Path('SHA256SUMS').read_text().splitlines():
        h,k=row.split('  ',1)
        need(digest(Path(k).read_bytes())==h,k)
    openings={}
    keys=set()
    for group,seq in read('openings.json').items():
        for r in seq:
            g=opening(r['seed'])
            need([m.to_list() for m in g.moves]==r['moves'] and r['id'] not in openings,'opening')
            new={family(p) for p in g.positions[9:]}
            need(not new.intersection(keys),'cross book')
            keys.update(new)
            openings[r['id']]=''.join(chr(n+33) for m in r['moves'] for n in m)
    games=verify_data()
    sch=read('schedule.json')
    tables={}
    cfg=read('protocol.json')
    tag=fingerprint(read('match-freeze.json'))
    scores=read('scores.json')
    count=0
    for tier in ['external','main','standard']:
        pairs=[k+'-Misty' for k in ['D','W','U','T','H0']] if tier=='external' else cfg['pairs']
        tables[tier]=replay_table('',tier,sch[tier],pairs,tag,cfg[tier+'_nodes'])
        for k,v in tables[tier].items():
            count+=v.size
            need(scores[tier][k]['WDL']==[int((v==i).sum()) for i in (1,.5,0)] and scores[tier][k]['score']==v.mean(),'WDL')
    ext,low,high=tables.values()
    for k,val in scores['differences'].items():
        a,b=k.split('-')
        d=ext[a]-ext[b]
        need(boot(d)==val['score'] and d.mean(axis=(0,2)).tolist()==val['seed'] and
             d.mean(axis=(0,1)).tolist()==val['side_minus_plus'],'paired')
        for r,num in zip('WDL',[1,.5,0]):
            need(boot((ext[a]==num)*1.-(ext[b]==num)*1.)==val[r],'delta')
        if b!='H0':
            need(boot(low[k])==val['low'] and boot(high[k])==val['high'] and
                 boot(high[k]-low[k][:len(high[k])])==val['high_minus_low'],'internal')
            for pair,v in val['from_right_to_left'].items():
                need(int(((ext[b]=='LDW'.index(pair[0])/2)&(ext[a]=='LDW'.index(pair[1])/2)).sum())==v,'transition')
    n27=0
    if read('c27.json')['status']=='COMPLETE':
        p=read('c27/schedule.json')
        for tier,x in p['tiers'].items():
            t=replay_table('c27/',tier,x['ids'],x['pairs'],p['tag'],x['nodes'])
            n27+=sum(y.size for y in t.values())
            if tier=='c27external':
                need(boot(t['B6']-t['B3'])==read('c27/results.json')['primary'],'C27')
        need(n27==2816,'C27 size')
    q=scores['differences']['T-U']
    confirm=(all(v['different']>=2048 for v in read('contrast.json').values()) and q['score'][0]>=.02
        and q['score'][1]>0 and min(q['seed'])>0 and scores['differences']['T-W']['score'][0]>0
        and q['W'][0]>0 and q['L'][0]<=.02 and q['low'][0]>=.47)
    need(confirm==read('decision.json')['confirm'],'decision')
    return dict(replayed=games,C27=n27,C30=count,confirm=confirm)


if __name__=='__main__':
    print(json.dumps(verify()))
