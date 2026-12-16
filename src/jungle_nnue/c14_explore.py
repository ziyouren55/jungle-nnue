"""C14-B bounded alternative moves. Isolated from the training pools."""
from collections import Counter
from concurrent.futures import wait, FIRST_COMPLETED
import multiprocessing as mp
import random
import subprocess
import sys
import time
import numpy as np
from . import c14_budget as base
from .engine_v2_field import pool
from .engine.native_direct_den import direct_threat
from .engine.rules import play as child, legal_moves
from .engine.verification import independent_moves
from .c14_budget import (ROOT, read, require, TRIAL, fingerprint, _write, Session,
    Game, Move, Position, replay, _family, make_openings, adjudicate, sha256_file)

CFG = read(ROOT/'configs/experiments/rl-c14/explore.json')
BASE = ROOT/CFG['output']
WIDTH = 4


def sides(i):
    return i//4, i%4>=2, 1 if (i+i//4)%2==0 else -1


def path(i):
    return BASE/f'game-{i:03}.json'


def decide(p,name,limits,stored=None):
    if stored is not None:
        require(stored['arm']=='simd-native','arm')
        TRIAL.audit_decision(p.to_dict(),stored,limits,base.portable[name],base.native,name=name)
        return stored
    d = TRIAL.measure(p,None,base.searchers[name],'simd-native',limits)
    require(d['result']['completed_depth']>0,'zero depth')
    return dict(arm='simd-native',**d)


def select(p,i,j,r,stored=None):
    best = r['move']
    if (j>=24 or r['completed_depth']<3 or abs(r['value'])>=1 or direct_threat(p.to_dict())):
        return best,{}
    alt = next((it['move'] for it in reversed(r['iterations'][:-1]) if it['move']!=best),None)
    if alt is None or p.board[alt[1]]:
        return best,{}
    a,b = (child(p,Move(*m)) for m in (best,alt))
    if (adjudicate(a) or adjudicate(b) or direct_threat(b.to_dict())
            or any(m.target==alt[1] for m in legal_moves(b))):
        return best,{}
    depth = r['completed_depth']-1
    limits = dict(max_depth=depth,max_nodes=8192)
    probes = [decide(pos,'M1',limits,None if stored is None else stored['probes'][k])
              for k,pos in enumerate((a,b))]
    eligible = all(x['result']['completed_depth']==depth and abs(x['result']['value'])<1
                   for x in probes)
    gap = abs(probes[0]['result']['value']-probes[1]['result']['value'])
    probability = .25 if eligible and gap<=.05 else 0.
    seed = CFG['rng']+1000*i+j
    take = random.Random(seed).random()<probability
    return (alt if take else best),dict(alt=alt,probes=probes,probability=probability,
                                       seed=seed,gap=gap,take=take)


def run_game(i):
    k,explore,side = sides(i)
    g = Game.replay(book[k]['log'])
    turns = []
    start = time.perf_counter()
    while adjudicate(g.position) is None:
        if (BASE/'STOP').exists():
            return
        p = g.position
        producer = p.side==side
        d = decide(p,'M1' if producer else 'H0',dict(max_nodes=8192 if producer else 3072))
        move,extra = d['result']['move'],{}
        if producer and explore:
            move,extra = select(p,i,len(turns),d['result'])
        g.push(Move(*move))
        turns.append(dict(main=d,extra=extra,move=move))
    item = dict(id=i,run=identity,elapsed=time.perf_counter()-start,turns=turns,log=g.to_dict(),
                overlap=any(_family(p) in blocked for p in g.positions[9:]))
    _write(path(i),dict(data=item,sha256=fingerprint(item)))


def load(i):
    rec = read(path(i))
    g = rec['data']
    require(g['run']==identity and g['id']==i and rec['sha256']==fingerprint(g),'record')
    return g


def verify(i):
    g = load(i)
    k,explore,side = sides(i)
    op = book[k]['log']
    log = g['log']
    states = replay(log)
    require(log['initial']==op['initial'] and log['moves'][:16]==op['moves'] and log['result']
            and len(states)==17+len(g['turns']),'log')
    c = Counter()
    seen,roots = set(),set()
    for j,t in enumerate(g['turns']):
        p = Position.from_dict(states[j+16])
        prod = p.side==side
        r = decide(p,'M1' if prod else 'H0',dict(max_nodes=8192 if prod else 3072),t['main'])['result']
        move,extra = r['move'],{}
        if prod and explore:
            move,extra = select(p,i,j,r,t['extra'])
        require(t['extra']==extra and move==t['move']==log['moves'][j+16]['move'],'policy')
        if prod:
            c['turns']+=1
            c['repeat']+=p.board in seen
            seen.add(p.board)
            roots.add(_family(p))
            c['probes']+=bool(extra)
            c['eligible']+=extra.get('probability',0)>0
            c['taken']+=extra.get('take',False)
            c['probe_nodes']+=sum(d['result']['nodes'] for d in extra.get('probes',[]))
            c['enter']+=move[1]==(3 if side==1 else 59)
            c['available']+=any(dst==(3 if side==1 else 59) for _,dst in independent_moves(p.to_dict()))
    require(g['overlap']==any(_family(Position.from_dict(s)) in blocked for s in states[9:]),'overlap')
    return dict(id=i,k=k,explore=explore,side=side,c=dict(c),roots=sorted(roots),elapsed=g['elapsed'],
                outcome=log['result']['winner']*side,overlap=g['overlap'])


def summarize(rows):
    keep = [k for k in range(len(rows)//4) if not any(r['overlap'] for r in rows[k*4:k*4+4])]
    require(len(keep)==CFG['families'] and len(rows)%4==0,'family coverage')
    out = {}
    scores = []
    for enabled in (False,True):
        group = [r for r in rows if r['k'] in keep and r['explore']==enabled]
        c = Counter()
        roots = set()
        for r in group:
            c.update(r['c'])
            roots.update(r['roots'])
        seconds = sum(r['elapsed'] for r in group)
        x = np.array([r['outcome'] for r in group])
        scores.append((x.reshape(-1,2).mean(axis=1)+1)/2)
        out['explore' if enabled else 'control'] = dict(counts=dict(c),unique=len(roots),
            wdl=[int(sum(x==v)) for v in (1,0,-1)],score=float(scores[-1].mean()),
            repeat=c['repeat']/c['turns'],seconds=seconds,per_hour=3600*len(roots)/seconds,
            changed_games=sum(r['c']['taken']>0 for r in group))
    idx = np.random.default_rng(CFG['rng']).integers(0,len(keep),(20000,len(keep)))
    diff = scores[1]-scores[0]
    return dict(identity=identity,raw=len(rows),accepted=keep,results=out,
                delta=float(diff.mean()),ci=np.quantile(diff[idx].mean(axis=1),[.025,.975]).tolist())


def prepare(lease):
    global book,blocked,identity
    prior = BASE.parent/'expand-v1'
    dest = BASE/'protocol.json'
    if dest.exists():
        require(sha256_file(BASE/'blocked.json')==read(dest)['history'],'history')
        blocked = set(read(BASE/'blocked.json'))
    else:
        require(lease is not None and sha256_file(prior/'summary.json')==CFG['expansion'],'parent')
        p = read(prior/'protocol.json')
        require(sha256_file(prior/'blocked.json')==p['history_hash'],'prior history')
        blocked = set(read(prior/'blocked.json'))
        for op in p['book']:
            blocked.update(_family(Position.from_dict(s)) for s in replay(op['log'])[9:])
        for j,f in enumerate(sorted(prior.glob('game-*.json'))):
            blocked.update(_family(Position.from_dict(s)) for s in replay(read(f)['data']['log'])[9:])
            if j%40==0 and lease.pulse(stage='history',done=j):
                return False
        _write(BASE/'blocked.json',sorted(blocked))
    book = make_openings(dict(opening_seed=CFG['seed'],opening_plies=16,
                              opening_count=CFG['families']+CFG['reserve']),blocked)['games']
    p = dict(binding=binding,book=book,history=sha256_file(BASE/'blocked.json'))
    identity = fingerprint(p)
    if dest.exists():
        require(read(dest)==p,'protocol')
    else:
        _write(dest,p)
    return True


def run(lease):
    with pool(mp.get_context('fork'),CFG['cores']) as workers:
        start,end = 0,CFG['families']
        while start<end:
            require(end<=len(book),'reserve')
            pending = {workers.submit(run_game,i) for i in range(start*4,end*4) if not path(i).exists()}
            try:
                while pending:
                    done,pending = wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                    if lease.pulse(stage='games',done=len(list(BASE.glob('game-*.json'))),total=end*4):
                        return
                rejected = sum(any(load(i)['overlap'] for i in range(k*4,k*4+4)) for k in range(end))
                start,end = end,CFG['families']+rejected
            except BaseException:
                lease.stop.touch()
                raise
    lease.pulse(stage='played',raw=end*4)


def main(action):
    global binding
    require(action in ('run','verify') and not subprocess.check_output(
        ['git','status','--porcelain'],cwd=ROOT),'runtime')
    base.setup()
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    binding = dict(revision=revision,config=CFG,models=base.native['models'],
                   library=base.native['library'],python=sys.version)
    if action=='run':
        with Session(BASE,fingerprint(binding),CFG['seconds']) as lease:
            if prepare(lease):
                run(lease)
    else:
        require(read(BASE/'status.json')['state']=='completed','incomplete')
        prepare(None)
        n = len(list(BASE.glob('game-*.json')))
        with mp.get_context('fork').Pool(len(CFG['cores'])) as workers:
            summary = summarize(workers.map(verify,range(n),chunksize=1))
        dest = BASE/'summary.json'
        if dest.exists():
            require(read(dest)==summary,'summary changed')
        else:
            _write(dest,summary)
        print('verified',n,summary['results'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
