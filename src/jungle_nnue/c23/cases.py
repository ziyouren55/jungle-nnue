"""Small legal state fixtures for rules and accumulator tests only."""
from .logic import *


def state(pieces,side=1):
    b=[0]*63
    for i,v in pieces.items():
        b[i]=v
    return Position(tuple(b),side)


def fixtures():
    for name,p,moves in [
        ('den',state({10:3,34:-1}),[(10,3)]),
        ('guard',state({51:3,52:-8,13:-1}),[(51,52)]),
        ('trap',state({51:1,52:-8,13:-2}),[(51,52)]),
        ('jump',state({21:6,34:-1}),[(21,24)]),
        ('return',state({28:3,34:-3}),[(28,21),(34,27),(21,28),(27,34)]*50),
        ('recapture',state({28:3,14:-7}),[(28,21),(14,21)])]:
        g=Game(p)
        for m in moves:
            g.push(Move(*m))
        yield name,g


def test():
    for name,g in fixtures():
        need(Game.replay(g.to_dict()).positions==g.positions,name)
        p=g.positions[0]
        m=g.moves[0]
        a=flags(p,m,'exact')
        if name=='den':
            need(a['terminal'] and a['direct_den'] and not a['recapture'] and adjudicate(g.position).winner==1,name)
        if name in ('trap','guard'):
            need(a['capture'] and a['direct_den'] and g.position.no_capture==0,name)
        if name=='jump':
            need(g.position.board[24]==6,name)
        if name=='recapture':
            need(a['recapture'],name)
        if name=='return':
            need(not any(a.values()) and flags(p,m,'proven_loss')['terminal'] and
                 adjudicate(g.position).winner==0 and g.position.ply==g.position.no_capture==200,name)
    need([probability(v,'exact') for v in (-1,0,1)]==[0,.5,1] and
         probability(9999,'proven_win')==1 and probability(-9999,'proven_loss')==0,'q')
    for v,kind in [(float('nan'),'exact'),(0,'lower'),(.5,'upper'),(3,'exact')]:
        try:
            probability(v,kind)
        except ValueError:
            continue
        raise ValueError('invalid accepted')
    need([zscore(s,-1) for s in (1,-1)]==[0,1] and outcome(1,-1)=='L' and outcome(1,1)=='W','side')
    need(order(32,2321)!=order(32,2322),'order')
    rows=[dict(id=str(i),ply=i,family='test',quiet=False) for i in range(20)]
    ranking=sorted(rows,key=lambda r:digest('20261223|train|test|'+r['id']))
    for r in ranking[:10]+ranking[16:]:
        r['quiet']=True
    a,b=slots(rows,'train')
    need(sum(r['quiet'] for r in b)==14 and slots(rows[::-1],'train')==(a,b),'slots')
