"""C22 old-root response sensitivity and full-window search traces."""
from . import c21 as c
from .c22 import V2, V3, OUT, PRIORITY, tasks, branch, read, once, play, f, Game, Move


def trace(p, move, actual, limits):
    engine=f.searchers['H0']
    q=c.go(p,Move(*move))
    if c.adjudicate(q):
        return dict(terminal=c.adjudicate(q).to_dict())
    data=engine.search(q,**limits).to_dict()
    for it in data['iterations']:
        z=q
        for m in it['pv']:
            z=c.go(z,Move(*m))
        line=[move]+it['pv']
        mismatch=next((i for i,(m,n) in enumerate(zip(line,actual)) if m!=n),None)
        it.update(root_depth=it['depth']+1,root_value=-it['value'],bound='exact',
                  leaf=z.to_dict(),raw_wld=list(engine.evaluator.probabilities(z)) if not c.adjudicate(z) else None,
                  divergence=mismatch,actual=actual[:len(line)])
    return data


def old_cases():
    for row,log,a in sorted(tasks(), key=lambda t: (t[0]['id'] not in PRIORITY,t[0]['id'])):
        key=row['id']
        orig=read(V2/'branches'/(a['id']+'.json'))
        actual=[t['move'] for t in orig['turns']]
        g=Game.replay(log)
        def diagnose():
            limits=dict(max_nodes=262144,max_depth=9) if key in PRIORITY else dict(max_nodes=32768,max_depth=5)
            result=dict(deep=trace(g.position,a['move'],actual,limits))
            if key in ('F30','F113'):
                result['plain']=trace(g.position,a['move'],actual,dict(max_nodes=262144,max_depth=5,
                                     tt_capacity=0,use_ordering=False,stop_on_forced_loss=False))
            return result
        tr=once('old/'+a['id']+'.json',diagnose)
        if key in ('F16','F31'):
            for it in reversed(tr['deep'].get('iterations',[])):
                n=it['divergence']
                if n is not None and n%2==1:
                    for label,m in [('real',actual[n]),('pv',it['pv'][n-1])]:
                        name=a['id']+'-'+label
                        def resume():
                            h=Game.replay(log)
                            for xy in actual[:n]+[m]:
                                h.push(Move(*xy))
                            return dict(play(row,h.to_dict(),name,None,'T100'),offset=n,response=m)
                        once('counter/'+name+'.json',resume)
                    break
        for tier in (['M','M2'] if key in PRIORITY else ['M']):
            if c.time.monotonic()-c.start > 3600:
                return
            branch(row,dict(prefix=log),a['move'],tier)
