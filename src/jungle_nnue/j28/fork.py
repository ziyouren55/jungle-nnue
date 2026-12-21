"""Alternative moves at offline roots. No evaluation game uses these functions."""
import time
import streams
from ..c23.logic import (family,Move,Game,initial_position,adjudicate,legal_moves,probability,
                         zscore,replay,fingerprint,outcome)
from ..engine.rules import _play_legal
from .common import jobs,OUT,write,require,sha
from .learn import sample


def alternatives(p,original):
    return [a for a in sorted(legal_moves(p)) if a!=original and not adjudicate(_play_legal(p,a))]


def roots(g,turns,f,s):
    keys=[(p.board,p.side) for p in g.positions]
    eligible=[]
    for i,t in enumerate(turns,16):
        p=g.positions[i]
        if min(400-i,200-p.no_capture)>=40 and t['kind']=='exact' and any(
            a!=g.moves[i] and not adjudicate(_play_legal(p,a)) for a in legal_moves(p)):
            eligible.append(i)
    return streams.roots(f,s,keys,eligible)


def branch(j):
    start=time.monotonic()
    g=Game(initial_position())
    for xy in j['prefix']:
        g.push(Move(*xy))
    p=g.position
    label='G1-'+str(j['seed'])
    if label not in jobs.engines:
        jobs.engines[label]=jobs.engine(jobs.models,label)
    e=jobs.engines[label]
    ranks=[]
    forced=None
    turns=[]
    for a in alternatives(p,Move(*j['original'])):
        child=_play_legal(p,a)
        attempts=[]
        for n in (512,2048):
            r=e.search(child,max_nodes=n,tt_capacity=50000)
            attempts.append([n,r.nodes,r.completed_depth])
            if r.completed_depth:
                break
        if not r.completed_depth:
            ranks.append(dict(move=a.to_list(),attempts=attempts,failed=True))
            break
        require(r.move==r.pv[0] and r.iterations[-1]['value']==r.value and r.to_dict()['root_restored'],'candidate')
        kind=r.stop_reason if r.stop_reason.startswith('proven_') else 'exact'
        ranks.append(dict(move=a.to_list(),attempts=attempts,value=r.value,kind=kind,pv=r.iterations[-1]['pv'],
                          score=1-probability(r.value,kind)))
    require(ranks,'no alternative')
    if not ranks[-1].get('failed'):
        forced=min(ranks,key=lambda r:(-r['score'],r['move']))['move']
        g.push(Move(*forced))
        while not adjudicate(g.position):
            if time.monotonic()>=jobs.deadline or jobs.ctl.STOP.exists():
                return None
            t=jobs.search(label,g.position,8192)
            g.push(Move(*t['move']))
            turns.append(t)
    end=adjudicate(g.position)
    x=dict(**j,forced=forced,ranks=ranks,turns=turns,moves=[m.to_list() for m in g.moves],
           end=end.to_dict() if end else None,seconds=time.monotonic()-start)
    validate(x)
    path=jobs.path(j)
    write(path,jobs.compress(x))
    return sha(path)


def validate(x):
    g=Game(initial_position())
    for xy in x['prefix']:
        g.push(Move(*xy))
    require(x['moves'][:len(x['prefix'])]==x['prefix'],'branch prefix')
    legal=[a.to_list() for a in alternatives(g.position,Move(*x['original']))]
    ranks=x['ranks']
    for m,r in zip(legal,ranks):
        require(r['move']==m and [a[0] for a in r['attempts']]==[512,2048][:len(r['attempts'])]
                and all(0<=v<=n for n,v,d in r['attempts']),'candidate order')
        if not r.get('failed'):
            require(r['attempts'][-1][2]>0 and r['score']==1-probability(r['value'],r['kind']),'child sign')
    if not x['forced']:
        require(ranks[-1]['failed'] and x['end'] is None,'failed branch')
        return None
    require(len(ranks)==len(legal) and x['forced']==min(ranks,key=lambda r:(-r['score'],r['move']))['move'],'rank')
    g.push(Move(*x['forced']))
    for t in x['turns']:
        require(t['side']==g.position.side and 0<t['nodes']<=8192 and t['depth']>0,'reply')
        probability(t['v'],t['kind'])
        g.push(Move(*t['move']))
    require([m.to_list() for m in g.moves]==x['moves'] and adjudicate(g.position).to_dict()==x['end'],'branch outcome')
    return g


def select(x,main,protected,seen,hits):
    g=validate(x)
    if g is None:
        return [],{}
    root=len(x['prefix'])
    winner=x['end']['winner']
    local=set()
    candidates=[]
    delay=None
    keys=[(p.board,p.side) for p in g.positions[root+1:]]
    again=streams.first_loop([None]*16+keys)
    for i,t in enumerate(x['turns'],root+1):
        p=g.positions[i]
        k=family(p)
        if delay is None and k not in main:
            delay=i-root
        if i-root>16 or min(400-i,200-p.no_capture)<20 or len(legal_moves(p))<2:
            continue
        if k in local or k in main or k in protected or k in seen:
            reason='local' if k in local else 'main' if k in main else 'protected' if k in protected else 'prior'
            hits[reason]+=1
            continue
        local.add(k)
        q=probability(t['v'],t['kind'])
        candidates.append(sample(p,q,zscore(p.side,winner),x['family'],x['key'],root+1+again[2]-16 if again else None))
    seen.update(local)
    candidates.sort(key=lambda r:(r['ply']!=root+1,streams.key('child',x['family'],x['seed'],root,r['ply'])))
    return candidates,dict(delay=delay,again=bool(again),result=outcome(winner,g.positions[root].side))
