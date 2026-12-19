"""Current-position-only probes; future game labels kept separate."""
import csv
import time
from .c20_history import (e, f, OUT, TRAPS, DENS, Game, read, sheet, go, legal_moves,
                          adjudicate, act, square, can_capture, save, require)
from .c20_branches import compare


def pressure(p):
    traps=TRAPS[-p.side]
    # A hypothetical enemy on an empty defender trap is capturable at any rank.
    cover={}
    for x in sorted(traps):
        if not p.board[x]:
            board=list(p.board)
            board[x]=p.side*2
            cover[x]=[s for s in range(63) if can_capture(board,s,x)]
    candidates=[]
    for m in legal_moves(p):
        if m.target not in traps:
            continue
        q=go(p,m)
        lm=legal_moves(q)
        guards=[]
        answers=[]
        others=0
        for r in lm:
            if r.target!=m.target:
                others+=1
                continue
            guards.append(r.source)
            child=go(q,r)
            follow=[v for v in legal_moves(child) if v.target in traps]
            answers.append(dict(reply=act(q,r),same=any(v.target==m.target for v in follow),
                                switch=any(v.target!=m.target for v in follow),
                                moves=[act(child,v) for v in follow]))
        candidates.append(dict(move=act(p,m),target=m.target,guards=guards,answers=answers,
                               other_replies=others,counter_win=any(r.target==DENS[p.side] for r in lm),
                               terminal=adjudicate(q,lm) is not None))
    return dict(empty=cover,entries=candidates)


def inspect():
    rows=[]
    with (OUT/'traps.csv').open() as stream:
        events={(x['game_id'],int(x['ply_before'])):x for x in csv.DictReader(stream)}
    totals=0
    for r in csv.DictReader((OUT/'games.csv').open()):
        gid=r['game_id']
        cached=OUT/'games'/(gid+'.json')
        data=read(cached) if cached.exists() else read(e.BASE/r['tier']/('game-'+gid[-3:]+'.json'))['data']
        game=Game.replay(data['log'])
        for j,p in enumerate(game.positions[16:-1],16):
            start=time.perf_counter()
            z=pressure(p)
            totals+=time.perf_counter()-start
            entries=z['entries']
            if not entries:
                continue
            counts={c['target']:set(c['guards']) for c in entries}
            overlap=sum(map(len,counts.values()))-len(set.union(*counts.values()))
            event=events.get((gid,j))
            for c in entries:
                played=c['move']==act(p,game.moves[j])
                if played:
                    require(event and int(event['guards'])==len(c['guards']),'event mismatch')
                rows.append(dict(game_id=gid,ply_before=j,attack=p.side*int(r['side']),move=c['move'],
                    openings=len(counts),overlap=overlap,geometric=z['empty'].get(c['target']),
                    guards=len(c['guards']),sources=c['guards'],counter=c['counter_win'],
                    other=c['other_replies'],replies=c['answers'],same=any(a['same'] for a in c['answers']),
                    switch=any(a['switch'] for a in c['answers']),played=played,
                    den4=event['den4'] if played else None))
    require(sum(x['played'] for x in rows)==len(events),'all trap events')
    sheet('pressure',rows)
    save('features/overhead.json',dict(seconds=totals,positions=sum(int(r['n'])-16 for r in
        csv.DictReader((OUT/'games.csv').open())),actions=len(rows)))
    print('candidate entries',len(rows),totals)


def divergences():
    e.setup()
    for file in sorted((OUT/'branches').glob('*-D.json')):
        gid=file.name[:-7]
        path=OUT/'branches'/(gid+'-C.json')
        if not path.exists():
            continue
        c,d=read(path),read(file)
        row=c['row']
        game=Game.replay(c['log'])
        for i,(a,b) in enumerate(zip(c['turns'],d['turns']),row['k']-1):
            if a['move']==b['move']:
                continue
            if not a['move'] or not b['move']:
                break
            p=game.positions[i]
            item=dict(game_id=gid,k=i+1,student=p.side==row['side'],C=a['move'],D=b['move'])
            if item['student']:
                engine=f.searchers[row['model']]
                item['layers']=compare(engine,p,[a['move'],b['move']])
                item['A']=engine.search(p,max_nodes=c['N']).to_dict()
                item['B']=engine.search(p,max_nodes=4*c['N']).to_dict()
            print(gid,i+1,item['student'],[(z['text'],z['layers']) for z in item.get('layers',[])])
            save('divergences/'+gid+'.json',item)
            break


if __name__=='__main__':
    divergences()
    inspect()
