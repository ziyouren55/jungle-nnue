"""Post-lock explanatory probes. No decisions in C22 read their outputs."""
import time
from . import c21 as c
from .c22 import OUT, V2, read, e, f, play, Move, Game, once, prefix


def run():
    c.OUT=OUT
    c.start=time.monotonic()
    c.deadline=c.start+600
    e.setup()
    # Full-precision leaf evaluation, including archived examples.
    leaves={}
    for p in sorted((OUT/'decisions').glob('*.json')):
        d=read(p)
        m=d['choice']['moves']
        if m['A']==m['G']:
            continue
        for label in 'AG':
            x=next(t for t in d['rank']['rows'] if t['move']==m[label])
            for it in x['evidence']['iterations']:
                g=Game.replay(d['prefix'])
                for a in [x['move']]+it['pv']:
                    g.push(Move(*a))
                q=g.position
                leaves[c.position_hash(q)]=list(f.searchers['H0'].evaluator.probabilities(q)) if not c.adjudicate(q) else None
    c.save('leaves.json',leaves)
    b=read(V2/'branches/F31-10-9.json')
    ev=read(OUT/'old/F31-10-9.json')['deep']
    for dep in (4,8):
        it=next(x for x in ev['iterations'] if x['root_depth']==dep)
        n=it['divergence']
        for label,m in [('real',b['turns'][n]['move']),('pv',it['pv'][n-1])]:
            name='F31-10-9-d'+str(dep)+'-'+label
            if (OUT/'counter'/(name+'.json')).exists():
                continue
            g=prefix(b['log'],b['start']+n)
            g.push(Move(*m))
            x=play(dict(b,id='F31'),g.to_dict(),name,None,'T100')
            c.save('counter/'+name+'.json',dict(x,offset=n,response=m))


if __name__=='__main__':
    run()
