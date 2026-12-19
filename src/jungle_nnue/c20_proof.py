"""C20 bounded terminal tests. Negative status always means unknown."""
import ctypes as ct
import csv
from .c20_history import (OUT, e, f, save, sheet, read, Game, act, require, legal_moves,
                          go, adjudicate, remaining, DENS, Move, subprocess)
from .engine.native_search import CPosition


def bound(p,depth,side,goal=0,limit=200000):
    line=(ct.c_int*16)()
    nodes=ct.c_int()
    state=CPosition.from_position(p)
    value=lib.c20_bound(ct.byref(state),depth,side,goal,limit,line,ct.byref(nodes))
    require(state.position()==p,'undo')
    pv=[]
    reason=None
    if value!=-1:
        for j in range(depth):
            if line[2*j]<0:
                break
            m=Move(*line[2*j:2*j+2])
            require(m in legal_moves(p),'illegal proof')
            pv.append(act(p,m))
            p=go(p,m)
        outcome=adjudicate(p)
        if outcome:
            reason=outcome.reason
        if value==1:
            require(outcome and (outcome.winner==side or goal==2 and outcome.winner==0)
                    and (goal!=1 or reason=='den'),'bad witness')
    return dict(value=value,pv=pv,nodes=nodes.value,terminal=reason)


def initialize():
    global lib
    path=OUT/'bound.so'
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC','engine/native/c20_bound.cpp',
                    'engine/native/terra_f64.cpp','-o',str(path)],check=True)
    lib=ct.CDLL(str(path))


def alternatives(p,actual,d,all_moves=False):
    ordered=[actual]+[m for m in legal_moves(p) if m!=actual]
    rows=[]
    budget=200000
    for m in ordered:
        q=go(p,m)
        test=bound(q,d-1,-p.side,0,budget)
        budget-=test['nodes']
        rows.append(dict(move=m.to_list(),text=act(p,m),**test))
        if not all_moves and (rows[0]['value']!=1 or test['value']==0):
            break
    return rows


def special(game):
    p=game.positions[332]
    results=[]
    for m in legal_moves(p):
        q=go(p,m)
        r=dict(move=m.to_list(),text=act(p,m),R=remaining(q),capture=bool(p.board[m.target]),
               resets=[act(q,x) for x in legal_moves(q) if q.board[x.target]],
               threats=[act(q,x) for x in legal_moves(q) if x.target==DENS[p.side]])
        for k,s,goal in [('lost',-p.side,0),('win',p.side,0),('secure',p.side,2)]:
            r[k]=bound(q,5,s,goal)
        results.append(r)
    save('proof/333.json',results)
    print([(x['text'],x['secure']['value'],x['lost']['value']) for x in results],flush=True)


def run():
    initialize()
    roots={r['game_id']:r for r in read(OUT/'roots.json')}
    decisions=[]
    evidence=[]
    for r in csv.DictReader((OUT/'games.csv').open()):
        gid=r['game_id']
        if r['result']!='-1' and gid not in roots:
            continue
        src=OUT/'games'/(gid+'.json')
        if src.exists():
            log=read(src)['log']
        else:
            log=read(e.BASE/r['tier']/('game-'+gid.split('-')[1]+'.json'))['data']['log']
        game=Game.replay(log)
        n=len(game.moves)
        if gid=='T100-120':
            special(game)
        indices=set()
        if r['result']=='-1':
            indices.update([n-2,n-4,n-6,n-8])
        if gid in roots:
            indices.add(roots[gid]['k']-1)
        if gid=='T100-120':
            indices.update([328,330,332,334,336,338])
        for i in sorted(indices):
            p=game.positions[i]
            require(p.side==int(r['side']),'proof turn')
            for d in (2,4,6):
                if d==6 and i>=n-4:
                    continue
                test=bound(p,d,-p.side)
                den=bound(p,d,-p.side,1)
                moves=alternatives(p,game.moves[i],d)
                alt=next((a['text'] for a in moves[1:] if a['value']==0),None)
                item=dict(game_id=gid,ply_before=i,depth=d,whole=test['value'],den=den['value'],
                          actual=moves[0]['value'],alternative=alt,checked=len(moves),nodes=test['nodes'],
                          pv=test['pv'],terminal=test['terminal'])
                decisions.append(item)
                evidence.append(dict(**item,actions=moves))
    sheet('proof',decisions)
    save('proof/lines.json',evidence)
    print('bounded checks',len(decisions))


if __name__=='__main__':
    run()
