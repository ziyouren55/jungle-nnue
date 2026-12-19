"""Offline risk vs observed tactics for every occupied trap entry, with counterexamples."""
import csv
import time
from collections import defaultdict
from .c20_history import OUT, e, f, read, sheet, save, Game, go, act, legal_moves, TRAPS, require, adjudicate
from .c20_proof import bound, initialize


def run():
    e.setup()
    initialize()
    rmap={(r['game_id'],int(r['ply_before'])):r for r in csv.DictReader((OUT/'pressure.csv').open())
          if r['played']=='True'}
    records=[]
    extra=[]
    for r in csv.DictReader((OUT/'games.csv').open()):
        gid=r['game_id']
        stored=OUT/'games'/(gid+'.json')
        doc=read(stored) if stored.exists() else read(e.BASE/r['tier']/('game-'+gid[-3:]+'.json'))['data']
        g=Game.replay(doc['log'])
        if gid in ('T100-012','T100-193'):
            save('cases/'+gid+'.json',dict(log=doc['log']))
        model=f.searchers[r['model']].evaluator
        for i,m in enumerate(g.moves):
            if (gid,i) not in rmap:
                continue
            x=rmap[gid,i]
            p=g.positions[i+1]
            if adjudicate(p):
                continue
            s=-p.side
            w,l,d=model.probabilities(p)
            defenders=[a for a in legal_moves(p) if a.target==m.target]
            replies=[]
            for a in defenders:
                q=go(p,a)
                for b in legal_moves(q):
                    if b.target not in TRAPS[-s]:
                        continue
                    z=go(q,b)
                    replies.append([act(q,b),sum(v.target==b.target for v in legal_moves(z)),
                                    adjudicate(z) is not None])
            forced=bound(p,4,s,1)
            records.append(dict(game_id=gid,ply_before=i,model=r['model'],side=x['attack'],
                guards=len(defenders),possible=x['same']=='True' or x['switch']=='True',
                unguarded=any(not a[1] and not a[2] for a in replies),replies=replies,
                win=l,draw=d,loss=w,forced4=forced['value'],den4=x['den4'],pv=forced['pv']))
        if r['result']!='-1':
            continue
        n=len(g.moves)
        for i in range(max(16,n-24),n-8):
            p=g.positions[i]
            if p.side!=int(r['side']):
                continue
            actual=bound(g.positions[i+1],5,-p.side,1)
            if actual['value']==1:
                alt=bound(p,6,-p.side,1)
                extra.append(dict(game_id=gid,k=i+1,actual=actual,whole=alt))
    sheet('risk',records)
    save('proof/earlier.json',extra)
    print('risk',len(records),'earlier',len(extra),'choices',sum(a['whole']['value']==0 for a in extra))


if __name__=='__main__':
    run()
