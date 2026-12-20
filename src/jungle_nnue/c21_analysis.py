"""Offline C21 PV evidence and descriptive tables, without changing the searcher."""
import itertools
from collections import Counter
import csv
import json
from .c21 import (e,f,OUT,read,save,Game,Move,act,adjudicate,legal_moves,nearby,
                  position_hash,remaining,go,require,BUDGET)
from .c20_history import cycle_rows, TRAPS
from .c21_metrics import tally
from .c21_verify import verify


def sheet(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as stream:
        w=csv.DictWriter(stream,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def inspect_game(path,cycles,events):
    obj=read(path)
    game=Game.replay(obj['log'])
    plys=game.positions
    s=obj['side']
    n=obj['start']
    seen={}
    repeats=[]
    for p in plys[16:]:
        k=p.board,p.side
        if k in seen and p.ply>=n:
            repeats.append((p.ply,p.ply-seen[k]))
        seen[k]=p.ply
    segments=cycle_rows(plys,game.moves,s)
    base=dict(game=path.stem,kind=path.parent.name,result=obj['result'],reason=obj['log']['result']['reason'],
              first_repeat=repeats[:1],repeats=len(repeats),end_nc=game.position.no_capture)
    relevant=[r for r in segments if r['end']>=n]
    for r in relevant:
        cycles.append(dict(**base,nc=plys[r['end']].no_capture,**r))
    if not relevant:
        cycles.append(base)
    radii={('own' if a==s else 'opp')+str(rad):next((p.ply for p in plys[16:] if nearby(p,a,rad)>=2),None)
           for a in (s,-s) for rad in (4,3,2)}
    events.append(dict(**base,**radii))
    for i,m in enumerate(game.moves[n:],n):
        p,q=plys[i:i+2]
        if m.source in TRAPS[-p.side] or m.target in TRAPS[-p.side]:
            answers=[a for a in legal_moves(q) if a.target==m.target]
            replies={act(q,a):[act(go(q,a),b) for b in legal_moves(go(q,a)) if b.target in TRAPS[-p.side]]
                     for a in answers}
            events.append(dict(**base,k=i+1,action=act(p,m),side=p.side*s,R=remaining(p),
                            enter=m.target in TRAPS[-p.side],guards=len(answers),answers=replies,
                            taken=i+1<len(game.moves) and game.moves[i+1].target==m.target))


def pvdata(x,b,p,engine):
    q=go(p,Move(*x['move']))
    lines=[]
    actual=[r['move'] for r in b['turns'][1:]]
    for it in x.get('evidence',{}).get('iterations',[]):
        ms=it['pv']
        z=q
        seen={(p.board,p.side),(q.board,q.side)}
        repeat=False
        for xy in ms:
            m=Move(*xy)
            require(m in legal_moves(z),'pv')
            z=go(z,m)
            repeat|=(z.board,z.side) in seen
            seen.add((z.board,z.side))
        end=adjudicate(z)
        lines.append(dict(depth=it['depth']+1,pv=ms,first_delta=next((j for j,(a,b) in enumerate(zip(ms,actual),2)
                    if a!=b),None),leaf=z.to_dict(),terminal=end.to_dict() if end else None,repeat=repeat,
                    offline_leaf_wld=None if end else engine.evaluator.probabilities(z)))
    return lines


def analyze():
    e.setup()
    outcomes,trans,stats=tally(OUT)
    save('summary.json',stats)
    sheet('outcomes',outcomes)
    sheet('transitions',trans)
    rows=read(OUT/'book.json')['rows']
    sheet('families',[dict(id=r['id'],side=r['side'],tier=r['tier'],seed=r['seed'],
        hash=r['log']['moves'][-1]['position_sha256']) for r in rows])
    missing=read(OUT/'book.json')['excluded']
    for r in rows:
        if not (OUT/'groups'/(r['id']+'.json')).exists():
            missing.append(dict(seed=r['seed'],id=r['id'],reason='no eligible trigger'))
    sheet('excluded',missing)
    cycles,events=[],[]
    for sub in ['games','branches','references']:
        for path in sorted((OUT/sub).glob('*.json')):
            inspect_game(path,cycles,events)
    sheet('cycles',cycles)
    sheet('events',events)
    roots,changes,repeat,fees=[],[],[],[]
    evidence={}
    for folder in (OUT/'logs').glob('cuda-64*'):
        for line in (folder/'responses.jsonl').open():
            a=json.loads(line)
            evidence[a['id']]=a
    with (OUT/'rankings.jsonl').open('w') as ranks,(OUT/'teachers.jsonl').open('w') as teachers:
        for row in outcomes:
            key=row['id']
            g=read(OUT/'groups'/(key+('R' if row['stage']=='repeat' else '')+'.json'))
            rank=read(OUT/'ranks'/(key+'.json'))
            teach=read(OUT/'teachers'/(key+'.json'))['choice']
            branches={z['id']:read(OUT/'branches'/(z['id']+'.json')) for z in g['rows']}
            if g['repeat']:
                for k,b in branches.items():
                    a=read(OUT/'branches'/(k.replace('R-','-')+'.json'))
                    repeat.append(dict(id=k,original=a['result'],repeat=b['result'],
                        first_delta=next((i for i,(m,n) in enumerate(zip(a['turns'],b['turns']),1)
                                          if m['move']!=n['move']),None)))
                continue
            q=evidence[teach['id']]
            require(q['chosen_move']==teach['move'] and all(s['values']['visits']==64 for s in q['search_stages']),'D64')
            ranks.write(json.dumps(dict(id=key,**rank),ensure_ascii=False)+'\n')
            teachers.write(json.dumps(dict(root=key,response=q),ensure_ascii=False)+'\n')
            natural=read(OUT/('references' if 'p' in key else 'games')/(g['family']+'.json'))
            j=g['ply']
            p=Game.replay(natural['log']).positions[j]
            require(q['state']['board']==list(p.board),'teacher board')
            roots.append(dict(**row,root_hash=g['hash'],nc=p.no_capture,R=remaining(p),side=p.side,
                     prior_teacher=int(key.split('p')[1]) if 'p' in key else 0,
                     O=natural['log']['moves'][j]['move'],student=rank['A'],teacher=teach['move'],
                     s=rank['top'],rank_seconds=rank['seconds'],D64_seconds=teach['seconds'],
                     step=j+1,pv=rank['normal']['pv']))
            picked={}
            for z in g['rows']:
                b=branches[z['id']]
                x=next(x for x in rank['rows'] if x['move']==z['move'])
                picked[z['id']]=x
                fees.append(dict(root=key,id=z['id'],sources=z['sources'],stage=row['stage'],elapsed=b['elapsed'],
                                  opp=sum(w['seconds'] for w in b['turns'][1::2]),
                                  nodes=sum(w['nodes'] for w in b['turns'][2::2]),result=b['result']))
            engine=f.searchers['H0']
            for a,b in itertools.combinations(g['rows'],2):
                if a['result']==b['result']:
                    continue
                x,y=[picked[z['id']] for z in (a,b)]
                seq=[('static',x['static']-y['static'])] if 'static' in x and 'static' in y else []
                seq.extend((k,x['layers'][k]-y['layers'][k]) for k in rank['common'])
                nonzero=[v for v in seq if v[1]]
                flip=next((v[0] for u,v in zip(nonzero,nonzero[1:]) if v[1]*u[1]<0),None)
                changes.append(dict(root=key,left=a['id'],right=b['id'],gap=seq,flip=flip))
                for z in (a,b):
                    path='pv/'+z['id']+'.json'
                    if (OUT/path).exists():
                        continue
                    v=picked[z['id']]
                    q=go(p,Move(*v['move']))
                    shallow=None
                    if not adjudicate(q):
                        shallow=engine.search(q,max_depth=3,max_nodes=32768,tt_capacity=0,
                                              use_ordering=False,stop_on_forced_loss=False).to_dict()
                    save(path,dict(pv=pvdata(v,branches[z['id']],p,engine),cold_no_tt=shallow))
    sheet('roots',roots)
    sheet('pairs',changes)
    sheet('replication',repeat)
    sheet('cost',fees)
    coverage=[]
    for z in outcomes:
        if z['stage']!='main' or z['depth']<4:
            continue
        g=read(OUT/'groups'/(z['id']+'.json'))
        seen=set()
        won=False
        for a in ('A','S1','S2','S3','T'):
            row=next((r for r in g['rows'] if a in r['sources']),None)
            if row is None:
                continue
            fresh=row['id'] not in seen
            gain=not won and row['result']==1
            won|=gain
            seen.add(row['id'])
            coverage.append(dict(root=z['id'],source=a,new_win=int(gain),extra=int(fresh),
                            seconds=row['elapsed'] if fresh else 0))
    sheet('coverage',coverage)
    save('budget.json',dict(nodes=BUDGET,rank_nodes=32768,root_depth=6,seconds=read(OUT/'clock.json'),
          pilot=read(OUT/'pilot.json'),limit=14400,teacher=64,defense=10))
    print(verify(OUT),len(changes),len(repeat))


if __name__=='__main__':
    analyze()
