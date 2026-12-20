"""Frozen C22 paired experiment. Run with python -B -m jungle_nnue.c22 all."""
import fcntl
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import time
from collections import Counter

from . import c21 as c
from .c21 import (read, require, digest, e, f, Game, Move, legal_moves, adjudicate,
                  position_hash, prefix, PRIOR, once, save)
from .c21_recheck import V2, OUT as V3, KEYS, tasks
from .c22_policy import select, trigger, paired, SEED

V1 = c.OUT
OUT = f.ROOT/'artifacts/runs/rl-c22/20261220-v1'
N = 21194
T100 = dict(f.TIER)
M = 200001
LIMITS = dict(T100=T100, M=dict(depth=24,movetime=0,nodes=M),
              M2=dict(depth=24,movetime=0,nodes=2*M))
CONFIG = dict(seed=SEED, nodes=N, child=[5,32768], deep=[9,262144], limits=LIMITS,
              tt=50000, noise=0, misty_seed=1729, threads=1, seconds=14400,
              history='full game for trigger and replay, H0 position, Misty FEN without reps',
              bounds='completed full-window direct-den iterations only', batch=16, planned=128)
PRIORITY = ('F16','F31','F30','F113')


def sha(obj):
    return digest(json.dumps(obj,sort_keys=True,separators=(',',':')))


def openings():
    cfg=read(e.BASE/'book/protocol.json')
    blocked=set(read(e.checked(cfg['blocked'])))
    def include(log):
        game=Game.replay(log)
        blocked.update(digest(f._family(p)) for p in game.positions[9:])
    for r in read(e.checked(cfg['book']))['games']:
        include(r['log'])
    for tier in e.COUNTS:
        for r in read(e.BASE/tier/'records.json'):
            gid=tier+'-%03d'%r['id']
            path=PRIOR/'games'/(gid+'.json')
            include(read(path)['log'] if path.exists() else read(e.checked(r['source']))['data']['log'])
    for sub in ['branches','cases','supplement']:
        for path in (PRIOR/sub).glob('*.json'):
            include(read(path)['log'])
    # make_openings checks raw keys via membership/intersection, so compare digests explicitly.
    for old in (V1,V2,V3):
        if (old/'book.json').exists():
            for row in read(old/'book.json')['rows']:
                include(row['log'])
        for folder in ('games','branches','references'):
            for p in (old/folder).glob('*.json'):
                include(read(p)['log'])
    pool=f.make_openings(dict(opening_seed=76300000,opening_count=384,opening_plies=16))
    rejected=[dict(seed=i,reason='generator') for i in pool['rejected_seeds']]
    rows=[]
    for i,a in enumerate(sorted(pool['games'], key=lambda a:digest(str(SEED)+str(a['seed'])))):
        fam={digest(f._family(p)) for p in Game.replay(a['log']).positions[9:]}
        if fam & blocked:
            rejected.append(dict(seed=a['seed'],order=i,reason='protected'))
            continue
        j=len(rows)
        rows.append(dict(**a,id=f'C{j:03}',side=1 if j%2==0 else -1,cohort='loop',tier='T100',order=i))
        blocked.update(fam)
        if len(rows)==160:
            break
    require(len(rows)==160,'book shortage')
    return dict(rows=rows[:128],holdout=rows[128:],excluded=rejected)


def regression():
    from .c21_metrics import tally
    out,_,stats=tally(V2)
    main=[x for x in out if x['stage']=='main' and x['depth']>=4]
    require((stats['trigger'],len(main),stats['draw']['n'],19-stats['cross']['neither'])==(48,35,19,5),'v2')
    au=paired(main,'A','U')
    require((au['DW'],au['DL'],au['delta'],paired(main,'A','T')['delta'])==(3,6,0,3),'math')
    nodes=[]
    total=0
    for r in read(V2/'book.json')['rows']:
        nat=read(V2/'games'/(r['id']+'.json'))
        nodes.extend(t['nodes'] for t in nat['turns'] if t['actor']=='T100')
        if r['cohort']=='loop':
            total+=1
            g=Game.replay(nat['log'])
            j=trigger(g,r['side'])
            path=V2/'groups'/(r['id']+'.json')
            require(j==c.trigger(r,g)==(read(path)['ply'] if path.exists() else None),'old trigger')
    require(total==96 and round(statistics.median(nodes))==M,'calibration')
    ranks={}
    trials=read(V3/'recheck.json')
    require(len(trials)==99,'v3')
    checks=[]
    for row,log,a in tasks():
        k=row['id']
        g=Game.replay(log)
        if k not in ranks:
            r=c.rank(g,'H0',N)
            old=read(V2/'ranks'/(k+'.json'))
            require(r['A']==old['A'] and r['top']==old['top'] and
                    [x['layers'] for x in r['rows']]==[x['layers'] for x in old['rows']],k)
            ranks[k]=r['top']
        for i,folder in enumerate((V2,V3,V3,V3)):
            name=(str(i)+'-' if i else '')+a['id']
            b=read(folder/'branches'/(name+'.json'))
            h=Game.replay(b['log'])
            require(h.moves[:len(g.moves)]==g.moves and h.moves[len(g.moves)].to_list()==a['move']
                    and b['result']==row['side']*b['log']['result']['winner'],'replay')
            if i:
                t=next(t for t in trials if t['id']==a['id'] and t['round']==i)
                require(t['path']==digest(json.dumps(b['log']['moves'])) and t['result']==b['result'],'v3 hash')
        if k in PRIORITY[:2] and 'U' in a['sources']:
            g.push(Move(*a['move']))
            replies=[]
            for _ in range(2):
                with f.Misty(f.binary,OUT/'logs'/str(time.time_ns())) as opp:
                    z=opp.choose(g.position,LIMITS['M'])
                    replies.append([z['move'],z['nodes']])
            require(replies[0]==replies[1] and M<=replies[0][1]<=M+49,'M')
            checks.append([k,replies])
    return dict(checks=checks,nodes=len(nodes),median=M,tops=ranks,old=stats,au=au,trials=99)


def decide(g):
    start=time.perf_counter()
    r=c.rank(g,'H0',N)
    for x in r['rows']:
        x['bound']='terminal' if 'terminal' in x else 'exact'
    s=select(g,r)
    elapsed=time.perf_counter()-start
    normal=r['normal']
    cost=[x['evidence'] for x in r['rows'] if 'evidence' in x] if s['ranked'] else []
    budget=normal['nodes']+sum(x['nodes'] for x in cost)
    b=normal if not cost or budget==N else f.searchers['H0'].search(g.position,max_nodes=budget).to_dict()
    s['moves']['B']=b['move']
    return dict(prefix=g.to_dict(),rank=r,choice=s,B=b,budget=budget,static=len(cost),
                gseconds=elapsed if s['ranked'] else normal['seconds'],wall=elapsed,
                geval=normal['evaluations']+sum(x['evaluations'] for x in cost)+len(cost))


def play(row,log,name,move,tier):
    try:
        f.TIER=LIMITS[tier]
        x=c.play(row,log,name,move)
        x['opponent']=tier
        for t in x['turns']:
            if t['actor']=='T100':
                t['stop_inferred']=('nodes' if t['nodes']>=f.TIER['nodes'] else
                    'depth' if t['completed_depth']==24 else 'early/time' if tier=='T100' else 'early')
        return x
    finally:
        f.TIER=T100


def branch(row,d,m,tier):
    name=f"{row['id']}-{tier}-{m[0]}-{m[1]}"
    path='branches/'+name+'.json'
    token=sha([d['prefix'],m,LIMITS[tier],1729])
    def run():
        return dict(play(row,d['prefix'],name,m,tier),token=token)
    b=once(path,run)
    require(b['token']==token and b['log']['moves'][b['start']]['move']==m,'branch')
    return b


def family(row,stage='main'):
    k=row['id']
    nat=once('games/'+k+'.json',lambda:play(row,row['log'],k,None,'T100'))
    g=Game.replay(nat['log'])
    j=c.trigger(row,g)
    require(j==trigger(g,row['side']),'trigger')
    if j is None:
        return
    root=prefix(nat['log'],j)
    d=once('decisions/'+k+'.json',lambda:decide(root))
    require(d['prefix']==root.to_dict(),'prefix')
    first=stage=='main'
    side=stage=='alternate'
    keys='AGUB' if first else ('AG' if side else ['S'+str(i) for i in range(1,6)])
    moves={tuple(d['choice']['moves'][a]) for a in keys if d['choice']['moves'].get(a)}
    for m in sorted(moves,key=lambda m:digest(str(SEED)+k+str(m))):
        branch(row,d,list(m),'M' if side else 'T100')
    return d


def elapsed():
    return time.monotonic()-c.start


def main_batch(rows):
    for row in rows[:16]:
        family(row)
    def sizing():
        seconds=elapsed()-read(OUT/'phase.json')['seconds']
        left=max(0,11700-elapsed())
        return dict(seconds=seconds,batches=min(8,1+int(left/max(1,seconds*1.15))),
                    rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    retries=len(list((OUT/'errors').glob('*.json'))))
    pilot=once('pilot.json',sizing)
    print('PILOT',pilot,flush=True)
    rows=rows[:16*pilot['batches']]
    for i,row in enumerate(rows[16:],17):
        family(row)
        if i%16==0:
            print('batch',i,elapsed(),flush=True)
    save('main.json',dict(n=len(rows),seconds=elapsed()))
    return rows


def extras(rows):
    top=[]
    alt=[]
    for row in rows:
        k=row['id']
        p=OUT/'decisions'/(k+'.json')
        if p.exists():
            d=read(p)
            m=d['choice']['moves']
            if d['rank']['depth']>=4 and m.get('S5'):
                top.append(row)
            if m['G']!=m['A']:
                alt.append(row)
    for stage,items in [('top',top[:16]),('alternate',alt[:8])]:
        for r in items:
            if elapsed()>13200:
                return
            family(r,stage)
            save('done/'+stage+r['id']+'.json',dict(seconds=elapsed()))
    for row in top[:16]:
        k=row['id']
        d=read(OUT/'decisions'/(k+'.json'))
        m=d['choice']['moves']
        values={a:branch(row,d,m[a],'T100')['result'] for a in ('A','G','S1','S2','S3')}
        for a in ('S1','S2','S3'):
            if values[a]>max(values['A'],values['G']) and elapsed()<13200:
                for label in ('A','G',a):
                    branch(row,d,m[label],'M')


def run(stage):
    c.OUT=OUT
    c.start=time.monotonic()-(read(OUT/'clock.json')['seconds'] if (OUT/'clock.json').exists() else 0)
    c.deadline=c.start+13500
    b=e.setup()
    old=read(V2/'manifest.json')
    require(old['revision'].startswith('dd58b97') and read(V3/'manifest.json')['revision'].startswith('4592a93'),'baseline')
    for k in ('models','library','misty','identities','build','t100'):
        require(json.loads(json.dumps(b[k]))==old['binding'][k],k)
    stamp=json.loads(json.dumps(dict(binding=b,config=CONFIG,revision=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip(),files={p.name:f.sha256_file(p) for p in
        sorted(c.f.ROOT.glob('src/jungle_nnue/c22*.py'))},cpu=os.uname().machine)))
    if (OUT/'manifest.json').exists():
        require(read(OUT/'manifest.json')==stamp,'changed config')
    else:
        save('manifest.json',stamp)
    if stage=='preflight':
        return
    once('regression.json',regression)
    print('regression OK',elapsed(),flush=True)
    if stage=='regression':
        return
    book=once('book.json',openings)
    once('freeze.json',lambda:dict(book=sha(book),manifest=sha(stamp)))
    require(read(OUT/'freeze.json')==dict(book=sha(book),manifest=sha(stamp)),'freeze')
    if stage=='book':
        return
    from .c22_diagnose import old_cases
    if stage in ('old','all'):
        old_cases()
        print('old complete',elapsed(),flush=True)
    if stage=='old':
        return
    once('phase.json',lambda:dict(seconds=elapsed()))
    rows=main_batch(book['rows'])
    if stage in ('all','extras'):
        extras(rows)
    print('FINISHED',elapsed(),flush=True)


if __name__=='__main__':
    (OUT/'logs').mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage=sys.argv[1] if len(sys.argv)>1 else 'all'
        require(stage in ('preflight','regression','book','old','main','extras','all'),'stage')
        run(stage)
