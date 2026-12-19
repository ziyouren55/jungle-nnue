"""C20 historical replay and stratified sampling. All plies are zero-based before moves."""
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import c19_external as e
from .c19_external import f, read, checked, require
from .engine.game import Game, position_hash
from .engine.rules import Move, Position, legal_moves, adjudicate, _play_legal as go
from .captures import DENS, TRAPS, can_capture

OUT = f.ROOT/'artifacts/runs/rl-c20/20261219-v1'
FIX = {'T100-212':105, 'T100-120':333, 'T100-055':212, 'M5-017':44, 'M5-056':77, 'M5-003':130}
SEED = '20261219'
T = set().union(*TRAPS.values())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def save(name, data):
    dest = OUT/name
    dest.parent.mkdir(parents=True, exist_ok=True)
    f._write(dest, data)


def sheet(name, rows):
    dest = OUT/(name+'.csv')
    tmp = dest.with_suffix('.part')
    with tmp.open('w', newline='') as stream:
        w = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


def remaining(p):
    return min(400-p.ply, 200-p.no_capture)


def square(i):
    return 'abcdefg'[i%7]+str(i//7+1)


def act(p, m):
    return '·鼠猫狗狼豹虎狮象'[abs(p.board[m.source])]+square(m.source)+('×' if p.board[m.target] else '-')+square(m.target)


def near(x, side):
    return abs(x%7-3)+abs(x//7-DENS[side]//7)<=2


def segments(P):
    start = None
    for j in range(20, len(P)+1):
        if j<len(P) and P[j].board==P[j-4].board and P[j].side==P[j-4].side:
            if start is None:
                start = j
        elif start is not None:
            if j-start>=20:
                yield start-4, j-1
            start = None


def cycle_rows(P, M, u):
    result = []
    for a,b in segments(P):
        cells = {s:{x for i in range(a,a+4) if P[i].side==s for x in M[i].to_list()} for s in [1,-1]}
        near_by = {s:sum(any(near(x,s) for x in v) for v in cells.values()) for s in cells}
        z = int(bool(near_by[-u]))+2*bool(near_by[u])
        root = next((j for j in range(a+23,b) if P[j].side==u and remaining(P[j])>=40),None)
        result.append(dict(ply_before=a,end=b,matches=b-a-3,zone=['far','attack','defend','both'][z],
                           strict=z in (1,2) and max(near_by.values())==2,root=root,
                           pattern=' '.join(act(P[j],M[j]) for j in range(a,a+4)),
                           traps=[square(x) for x in sorted(T.intersection(set.union(*cells.values())))],
                           threat=any(any(m.target==DENS[-P[j].side] for m in legal_moves(P[j])) for j in range(a,a+4)),
                           exit=act(P[b],M[b]) if b<len(M) else None,R=remaining(P[b]),
                           exit_side=P[b].side*u if b<len(M) else None,
                           capture=bool(P[b].board[M[b].target]) if b<len(M) else None))
    return result


def escape(p, moves, u):
    safe = []
    for m in moves:
        q = go(p,m)
        if not any(z.target==DENS[u] for z in legal_moves(q)):
            safe.append(act(p,m))
    return safe


def analyze(gid, row, g, tables, nodes, samples):
    game = Game.replay(g['log'])
    P,M = game.positions,game.moves
    u,n = row['side'],len(M)
    term = adjudicate(P[-1])
    require(term and term.winner*u==row['outcome'] and term.reason==row['reason']
            and g['sides'][int(u<0)]==row['model'] and len(g['turns'])==n-16,'result mismatch '+gid)
    prefix = digest(json.dumps(g['log']['moves'][:16], sort_keys=True))
    base = dict(game_id=gid,tier=gid.split('-')[0],family=row['family'],opening=prefix,
                model=row['model'],side=u,result=row['outcome'])
    cycles = cycle_rows(P,M,u)
    longest = max(cycles,key=lambda c:c['matches'],default={})
    for j,c in enumerate(cycles):
        tables['cycles'].append(dict(**base,**c,first=j==0,last=j==len(cycles)-1,longest=c is longest))
    contacts,events = [],[]
    for s in [u,-u]:
        current = None
        for i in range(16,n+1):
            group = [x for x,v in enumerate(P[i].board) if v*s>0 and near(x,-s)]
            if group:
                if current is None:
                    current = dict(**base,attack=s*u,ply_before=i,left=i==16,
                                   first=[P[i].board[x] for x in group],second=None)
                    contacts.append(current)
                if len(group)>=2 and current['second'] is None:
                    current['second']=i
                current['end']=i
                current['to_end']=n-i
            else:
                current=None
    tables['contacts'].extend(contacts)
    short = []
    for i in range(16,n):
        p,m,q = P[i],M[i],P[i+1]
        s=p.side
        tr=g['turns'][i-16]
        r=tr['result']
        require(tr['actor']==g['sides'][int(s<0)] and r['move']==m.to_list(),'turn mismatch')
        if s==u:
            lm=legal_moves(p)
            if len(lm)>1:
                nodes[base['tier']+'-'+base['model']].append(r['nodes'])
            if n-i<=24 and term.winner==-u:
                safe=escape(p,lm,u)
                tables['defense'].append(dict(**base,ply_before=i,move=act(p,m),value=r['value'],
                         depth=r['completed_depth'],safe=len(safe),options=safe,unsafe=act(p,m) not in safe,
                         mate=r['value']<=-9600,legacy=r['value']<-9000))
        short.append([tr['actor'],r.get('value'),r.get('completed_depth'),r.get('nodes'),tr.get('elapsed',r.get('seconds'))])
        if m.target in T and i+1<n and len(samples)<32 and gid not in samples:
            samples[gid]=q.to_dict()
        if m.target not in TRAPS[-s]:
            continue
        lm=legal_moves(q)
        guard=[z.source for z in lm if z.target==m.target]
        geom=[x for x in range(63) if can_capture(q.board,x,m.target)]
        taken=i+1<n and M[i+1].target==m.target
        follow='none'
        if taken and i+2<n and M[i+2].target in TRAPS[-s]:
            follow='same' if M[i+2].target==m.target else 'switch'
        def count(j):
            return sum(v*s>0 and near(x,-s) for x,v in enumerate(P[j].board))
        active={P[j].board[M[j].source] for j in range(max(16,i-11),i+1)
                if P[j].side==s and any(near(x,-s) for x in M[j].to_list())}
        event=dict(**base,attack=s*u,ply_before=i,R=remaining(p),move=act(p,m),
                   first=not any(x['attack']==s*u for x in events),capture=bool(p.board[m.target]),
                   guards=len(guard),geom=len(geom),sources=guard,terminal=i+1==n,
                   counter=any(z.target==DENS[s] for z in lm),taken=taken,follow=follow,
                   simultaneous=count(i+1),recent=len(active),to_end=n-i-1)
        for k in [4,8,16]:
            event['den'+str(k)]=term.winner==s and term.reason=='den' and n-i-1<=k
        events.append(event)
    tables['traps'].extend(events)
    item=dict(**base,n=n,reason=term.reason,ours=row['ours'],opp=row['opp'],sha=row['source']['sha256'],
              zone=longest.get('zone','none'),strict=longest.get('strict',False),cycles=len(cycles),
              longest=longest.get('matches',0),has_chain=any(x['attack']==-1 and x['follow']!='none' for x in events))
    tables['games'].append(item)
    if base['tier']=='D10' or gid in FIX:
        save('games/'+gid+'.json',dict(game=item,log=g['log'],turns=short))
    return item,cycles,contacts,P


def select(data):
    candidates = defaultdict(list)
    excluded = []
    blocked = {data[k][0]['opening'] for k in FIX}
    def root(gid,k,label):
        r,_,_,P=data[gid]
        p=P[k-1]
        require(p.side==r['side'] and p.ply>=16 and not adjudicate(p),'bad root '+gid)
        return dict(**r,k=k,label=label,hash=position_hash(p),nc=p.no_capture,R=remaining(p))
    fixed=[root(g,k,'fixed') for g,k in FIX.items()]
    for gid,(r,cs,contacts,P) in data.items():
        tier,y=r['tier'],r['result']
        reason='not stratum'
        key=None
        k=None
        if r['opening'] in blocked:
            reason='fixed family'
        elif tier=='D10' and y<0:
            key='loss'+str(int(r['has_chain']))
            k=next((r['n']-j for j in (11,15,7) if r['n']-j>16),None)
        elif tier=='D10':
            key='draw'
            k=next((c['root']+1 for c in cs if c['root'] is not None),None)
            if not k:
                first=min((x['ply_before'] for x in contacts if x['attack']==-1),default=len(P))
                k=next((j+1 for a in (first,64) for j in range(a,len(P)-1)
                        if P[j].side==r['side'] and remaining(P[j])>=40),None)
        else:
            for c in cs:
                if c['root'] is None:
                    continue
                if tier=='T100':
                    key=('win' if y==1 else 'loss') if y else (c['zone'] if c['strict'] else 'other')
                elif not y:
                    pair=data['T100-'+gid.split('-')[1]][0]
                    require(all(pair[x]==r[x] for x in ('opening','model','side')),'M5 pairing')
                    key={1:'fromWin',-1:'fromLoss'}.get(pair['result'])
                k=c['root']+1
                break
        if key and k:
            label=tier+'-'+key
            candidates[label].append(root(gid,k,label))
        else:
            excluded.append(dict(game_id=gid,reason=reason if not key else 'no valid root'))
    quota={'T100-attack':6,'T100-defend':4,'T100-other':2,'T100-win':2,'T100-loss':2,
           'D10-loss1':4,'D10-loss0':4,'D10-draw':4,'M5-fromWin':2,'M5-fromLoss':2}
    chosen={}
    sheet('candidates',[x for v in candidates.values() for x in v])
    for label,count in quota.items():
        pool=candidates[label]
        used=Counter()
        seq=[]
        while pool and len(seq)<count:
            x=min(pool,key=lambda x:(used[x['opening']],used[x['model']],used[x['side']],digest(SEED+x['game_id'])))
            seq.append(x)
            pool.remove(x)
            used.update([x['opening'],x['model'],x['side']])
        chosen[label]=seq
        excluded.extend(dict(game_id=x['game_id'],reason='quota '+label) for x in pool)
    order=fixed[:2]
    for label in ['D10-loss1','D10-loss0','D10-draw','fixed','T100-attack','T100-attack','T100-defend']:
        if label=='fixed':
            order.append(fixed[2])
        elif chosen[label]:
            order.append(chosen[label].pop(0))
    order.extend([fixed[4],fixed[3],fixed[5]])
    order.extend(x for seq in chosen.values() for x in seq)
    sheet('roots',order)
    sheet('excluded',excluded)
    save('roots.json',order)
    print('roots',Counter(x['label'] for x in order),flush=True)


def replay():
    tables=defaultdict(list)
    nodes=defaultdict(list)
    samples={}
    data={}
    for tier,count in e.COUNTS.items():
        rows=read(e.BASE/tier/'records.json')
        require(len(rows)==count*8,'count')
        for i,r in enumerate(rows):
            gid=f'{tier}-{i:03}'
            require(r['id']==i and r['family']==i//8,'schedule')
            data[gid]=analyze(gid,r,read(checked(r['source']))['data'],tables,nodes,samples)
            if tier!='T100':
                require(all(data[gid][0][k]==data[f'T100-{i:03}'][0][k] for k in ('opening','model','side')),'pair')
        print(tier,len(rows),flush=True)
    games=tables['games']
    misty=[r for r in games if r['tier']!='D10']
    require(sum(r['cycles']>0 for r in misty)==181 and sum(r['strict'] for r in misty)==103,'loop totals')
    require(len(samples)==32,'feature sample')
    save('samples.json',samples)
    for k,v in tables.items():
        sheet(k,v)
    save('budget.json',{k:int(statistics.median(v)+.5) for k,v in nodes.items()})
    select(data)


def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    b=e.setup()
    m=dict(binding=b,seed=SEED,python=platform.python_version(),device='RTX 4070 Laptop',workers=1,
           revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
           inputs={t:f.sha256_file(e.BASE/t/'records.json') for t in e.COUNTS},
           rules='scoring0/DRAW/NONE 400/200',runtime=14400,restart='branch',path=str(OUT.relative_to(f.ROOT)))
    save('manifest.json',m)


if __name__=='__main__':
    initialize()
    replay()
