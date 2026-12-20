"""C23 portable board, classification and deterministic training-slot logic."""
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import random
from ..captures import DENS
from ..engine.game import Game, position_hash
from ..engine.rules import Move, Position, initial_position, adjudicate, legal_moves, play


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data if isinstance(data,bytes) else data.encode()).hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False))


def family(p):
    board=p.board if p.side==1 else tuple(-p.board[(8-y)*7+x] for y in range(9) for x in range(7))
    b=bytes(v+8 for v in board)
    reverse=b''.join(b[y:y+7][::-1] for y in range(0,63,7))
    return digest(digest(b'0:draw:none:'+min(b,reverse)))


def opening(seed):
    rng=random.Random(seed)
    g=Game(initial_position())
    for _ in range(16):
        if adjudicate(g.position):
            return None
        g.push(rng.choice(sorted(legal_moves(g.position))))
    return None if adjudicate(g.position) else g


def probability(value,kind):
    need(math.isfinite(value),'nonfinite')
    if kind=='exact' and -1<=value<=1:
        return (value+1)*.5
    if kind=='proven_win' and 9900<=value<=10000:
        return 1.
    if kind=='proven_loss' and -10000<=value<=-9900:
        return 0.
    if kind=='proven_draw' and value==0:
        return .5
    raise ValueError('unrecognized score or bound')


def zscore(side,winner):
    return (1+side*winner)*.5


def flags(p,m,kind):
    q=play(p,m)
    end=adjudicate(q)
    def threat(x):
        return any(a.target==DENS[-x.side] for a in legal_moves(x))
    def opponents(b):
        return sum(v*p.side<0 for v in b)
    return dict(capture=opponents(q.board)<opponents(p.board),
                terminal=bool(end) or kind.startswith('proven_'),
                direct_den=threat(p) or threat(replace(p,side=-p.side)),
                recapture=not end and any(a.target==m.target for a in legal_moves(q)))


def close_to_den(p,s):
    d=DENS[-s]
    return any(v*s>0 and abs(i%7-d%7)+abs(i//7-d//7)<=2 for i,v in enumerate(p.board))


def replay(x,collect=False):
    g=Game(initial_position())
    for m in x['moves']:
        g.push(Move(*m))
    end=adjudicate(g.position)
    if x.get('reject'):
        need(not end and len(g.moves)==16 and len(x['turns'])==1,'imbalance')
    else:
        need(end and end.to_dict()==x['end'],'result')
    if collect:
        need(len(x['turns'])==(1 if not end else len(g.moves)-16),'turn count')
        for j,t in enumerate(x['turns'],16):
            need(t['depth']>=1 and t['side']==g.positions[j].side and 0<t['nodes']<=x['nodes'],'decision')
            probability(t['v'],t['kind'])
            if end:
                need(t['move']==x['moves'][j],'best move')
            else:
                need(abs(t['v'])>.85 and Move(*t['move']) in legal_moves(g.position),'opening score')
        need(bool(x.get('reject'))==(abs(x['turns'][0]['v'])>.85),'opening cutoff')
    return g


def pool(x):
    if x.get('reject'):
        replay(x,True)
        return [],Counter(imbalance=1)
    g=replay(x,True)
    seen=set()
    roots=[]
    excluded=Counter()
    for j,t in enumerate(x['turns'],16):
        p=g.positions[j]
        if min(400-j,200-p.no_capture)<20:
            excluded['remaining']+=1
            continue
        if len(legal_moves(p))<2:
            excluded['forced']+=1
            continue
        key=family(p)
        if key in seen:
            excluded['repeat']+=1
            continue
        seen.add(key)
        tags=flags(p,g.moves[j],t['kind'])
        roots.append(dict(id=position_hash(p),key=key,ply=j,side=p.side,family=x['family'],
                          q=probability(t['v'],t['kind']),z=zscore(p.side,x['end']['winner']),
                          flags=tags,quiet=not any(tags.values()),attack=close_to_den(p,p.side),
                          defense=close_to_den(p,-p.side),pieces=sum(bool(v) for v in p.board)))
    return roots,excluded


def slots(rows,split):
    need(len(rows)>=16,'short family')
    rank=sorted(rows,key=lambda r:(digest(f"20261223|{split}|{r['family']}|{r['id']}"),r['ply'],r['id']))
    base=rank[:16]
    reserve=iter(r for r in rank[16:] if r['quiet'])
    quiet=[r if r['quiet'] else next(reserve,r) for r in base]
    need(len({r['id'] for r in quiet})==16,'replacement reuse')
    return base,quiet


def order(n,seed):
    ids=list(range(n))
    random.Random(seed).shuffle(ids)
    return ids


def outcome(winner,side):
    return 'LDW'[1+side*winner]
