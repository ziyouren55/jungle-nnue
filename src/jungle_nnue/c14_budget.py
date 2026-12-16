"""C14 fixed-node behavior comparison. No training or evaluation game reuse."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import numpy as np

from .engine_simd_trial import ROOT, SimdTrial, read, require
from .engine.game import Game
from .engine.rules import Move, Position, adjudicate
from .engine.verification import replay, independent_moves
from .engine_v2_screen import fingerprint, start_lane
from .restart_matches import _binding, _family, _write, make_openings
from .data.development import sha256_file
from .c12_session import Session

PHASE = os.environ.get('C14_PHASE','budget')
require(PHASE in ('budget','expand'),'unknown phase')
CFG = read(ROOT/f'configs/experiments/rl-c14/{PHASE}.json')
BASE = ROOT/CFG['output']
RUNS = ROOT/'artifacts/runs/engine-search'
TRIAL = SimdTrial()
WIDTH = len(CFG['budgets'])*2


def setup():
    global native, searchers, portable
    native = read(RUNS/'simd-v2/protocol.json')
    for name,ref in native['models'].items():
        require(ref['source']==read(RUNS/'e0-v1/cases.json')['players'][name], 'model binding')
        for key in ('source','artifact'):
            _binding(ROOT,ref[key])
    for key in ('library','baseline_library'):
        _binding(ROOT,native[key])
    _,searchers,portable,_ = TRIAL.load(native)
    require(all(s.identity['simd_backend']=='avx2' for s in searchers.values()),'AVX2 required')


def prepare(lease):
    global book, blocked, identity
    dest = BASE/'protocol.json'
    prior = RUNS/'e6-h0-v1'
    if dest.exists():
        saved = read(dest)
        require(sha256_file(BASE/'blocked.json')==saved['history_hash'],'protected set changed')
        blocked = set(read(BASE/'blocked.json'))
    elif PHASE=='expand':
        pilot = BASE.parent/'budget-v1'
        require(lease is not None and sha256_file(pilot/'summary.json')==CFG['pilot_sha256'],'pilot changed')
        previous = read(pilot/'protocol.json')
        require(previous['history_hash']==sha256_file(pilot/'blocked.json'),'pilot history')
        blocked = set(read(pilot/'blocked.json'))
        for item in previous['book']:
            blocked.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
        for j,path0 in enumerate(sorted(pilot.glob('game-*.json'))):
            item = read(path0)
            require(item['sha256']==fingerprint(item['data']) and
                    item['data']['run']==fingerprint(previous),'pilot game changed')
            blocked.update(_family(Position.from_dict(s)) for s in replay(item['data']['log'])[9:])
            if j%20==0 and lease.pulse(stage='pilot',done=j):
                return False
        _write(BASE/'blocked.json',sorted(blocked))
    else:
        require(lease is not None,'no protocol')
        blocked = set(read(prior/'blocked.json'))
        for name in ('e6-m1-v1','e6-h0-v1','v2-baseline-v1','v2-field-v1'):
            folder = RUNS/name
            require(read(folder/'status.json')['state']=='completed','incomplete history')
            def add(log):
                blocked.update(_family(Position.from_dict(s)) for s in replay(log)[9:])
            for opening in (read(folder/'openings.json')['games'] if (folder/'openings.json').exists()
                            else read(folder/'protocol.json')['openings']):
                add(opening['log'])
            for j,path in enumerate(sorted(folder.glob('game-*.json'))):
                if j%20==0 and lease.pulse(stage='history',folder=name,record=j):
                    return False
                item = read(path)
                add(item.get('data',item)['log'])
        _write(BASE/'blocked.json',sorted(blocked))
    book = make_openings(dict(opening_seed=CFG['seed'],opening_plies=16,
                              opening_count=CFG['families']+CFG['reserve']),blocked)['games']
    protocol = dict(binding=binding,book=book,history_hash=sha256_file(BASE/'blocked.json'))
    identity = fingerprint(protocol)
    if dest.exists():
        require(protocol==saved,'run changed')
    else:
        _write(dest,protocol)
    return True


def condition(i):
    k,j = divmod(i,WIDTH)
    return k, CFG['budgets'][j//2], 1 if (j+k)%2==0 else -1


def path(i):
    return BASE/f'game-{i:03}.json'


def play(i):
    k,budget,side = condition(i)
    game = Game.replay(book[k]['log'])
    turns = []
    start = time.perf_counter()
    while adjudicate(game.position) is None:
        if (BASE/'STOP').exists():
            return
        p = game.position
        name,n = ('M1',budget) if p.side==side else ('H0',CFG['opponent'])
        d = TRIAL.measure(p,None,searchers[name],'simd-native',dict(max_nodes=n))
        require(d['result']['completed_depth']>0,'zero depth')
        game.push(Move(*d['result']['move']))
        turns.append(dict(actor=name,arm='simd-native',**d))
    record = dict(id=i,run=identity,elapsed=time.perf_counter()-start,
                  cpu=sorted(os.sched_getaffinity(0)),log=game.to_dict(),turns=turns)
    replay(record['log'])
    _write(path(i),dict(data=record,sha256=fingerprint(record)))


def load(i):
    record = read(path(i))
    d = record['data']
    require(d['id']==i and d['run']==identity and record['sha256']==fingerprint(d),'game changed')
    return d


def overlap(log):
    return any(_family(Position.from_dict(s)) in blocked for s in replay(log)[9:])


def analyze(i):
    k,budget,side = condition(i)
    d = load(i)
    log = d['log']
    states = replay(log)
    op = book[k]['log']
    off = len(op['moves'])
    require(log['initial']==op['initial'] and log['moves'][:off]==op['moves'] and
            log['result'] and len(d['turns'])==len(states)-1-off,'log')
    c = Counter()
    seen,roots = set(),[]
    for j,t in enumerate(d['turns'],off):
        state = states[j]
        producer = state['side']==side
        name,n = ('M1',budget) if producer else ('H0',CFG['opponent'])
        require(t['actor']==name and t['arm']=='simd-native','actor')
        r = TRIAL.audit_decision(state,t,dict(max_nodes=n),portable[name],native,name=name)
        require(r['move']==log['moves'][j]['move'] and r['stop_reason']!='time_budget','move')
        if not producer:
            continue
        board = tuple(state['board'])
        roots.append(_family(Position.from_dict(state)))
        c['turns'] += 1
        c['repeat'] += board in seen
        seen.add(board)
        c['cycle4'] += j>=off+4 and state['board']==states[j-4]['board']
        c['nodes'] += r['nodes']
        c['depth'] += r['completed_depth']
        c['captures'] += board[r['move'][1]]!=0
        moves = independent_moves(state)
        den = 3 if side==1 else 59
        c['attack'] += any(dst==den for _,dst in moves)
        c['enter'] += r['move'][1]==den
        c['threat'] += any(dst==62-den for _,dst in independent_moves(dict(state,side=-side)))
        c['capture_chance'] += any(board[dst]!=0 for _,dst in moves)
        short = [it for it in r['iterations'] if it['cumulative_nodes']<=768]
        if short:
            c['covered'] += 1
            c['changed'] += short[-1]['move']!=r['move']
    return dict(id=i,k=k,budget=budget,side=side,outcome=side*log['result']['winner'],
                reason=log['result']['reason'],overlap=overlap(log),elapsed=d['elapsed'],
                counts=dict(c),roots=roots,moves=[x['move'] for x in log['moves'][off:]])


def summarize(rows):
    accepted = [k for k in range(len(rows)//WIDTH) if
                not any(r['overlap'] for r in rows[k*WIDTH:(k+1)*WIDTH])]
    require(len(accepted)==CFG['families'] and len(rows)%WIDTH==0,'family coverage')
    results,groups = {},{}
    for b in CFG['budgets']:
        games = sorted((r for r in rows if r['k'] in accepted and r['budget']==b),
                       key=lambda r:(r['k'],r['side']))
        groups[b] = games
        c,seen = Counter(),set()
        for g in games:
            c.update(g['counts'])
            unique = set(g['roots'])
            g['fresh'] = len(unique-seen)
            seen.update(unique)
        seconds = sum(g['elapsed'] for g in games)
        n = c['turns']
        wdl = [sum(g['outcome']==x for g in games) for x in (1,0,-1)]
        results[str(b)] = dict(wdl=wdl,score=(wdl[0]+wdl[1]*.5)/len(games),
            reasons=dict(Counter(g['reason'] for g in games)),seconds=seconds,counts=dict(c),
            unique=len(seen),unique_per_game=len(seen)/len(games),per_core_hour=3600*len(seen)/seconds,
            avg_depth=c['depth']/n,repeat=c['repeat']/n,cycle4=c['cycle4']/n,
            changed=c['changed']/c['covered'] if c['covered'] else None,
            high_repeat=sum(g['counts']['repeat']*2>=g['counts']['turns'] for g in games),
            capped=sum(min(16,g['fresh']) for g in games))
    compare = {}
    idx = np.random.default_rng(CFG['bootstrap']).integers(0,len(accepted),(20000,len(accepted)))
    for b in CFG['budgets'][1:]:
        zipped = list(zip(groups[768],groups[b]))
        delta = np.array([(y['outcome']-x['outcome'])/2 for x,y in zipped]).reshape(-1,2).mean(axis=1)
        divergence = [next((j for j,(u,v) in enumerate(zip(x['moves'],y['moves'])) if u!=v),None)
                      for x,y in zipped]
        compare[str(b)] = dict(delta=float(delta.mean()),
            ci95=np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist(),
            different=sum(v is not None for v in divergence),first_turn=sum(v in (0,1) for v in divergence))
    per_game = [{k:v for k,v in g.items() if k not in ('moves','roots')} for g in rows]
    return dict(identity=identity,accepted=accepted,raw=len(rows),results=results,compare=compare,
                paired_cap=sum(min(16,*(g['fresh'] for g in group)) for group in zip(*groups.values())),
                games=per_game)


def run(lease):
    ctx = mp.get_context('fork')
    cores = CFG['cores']
    queue = ctx.Queue()
    for cpu in cores:
        queue.put(cpu)
    with ProcessPoolExecutor(len(cores),mp_context=ctx,initializer=start_lane,initargs=(queue,)) as pool:
        start,end = 0,CFG['families']
        while start<end:
            require(end<=len(book),'reserve exhausted')
            pending = {pool.submit(play,i) for i in range(start*WIDTH,end*WIDTH) if not path(i).exists()}
            try:
                while pending:
                    done,pending = wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                    if lease.pulse(stage='games',done=len(list(BASE.glob('game-*.json'))),total=end*WIDTH):
                        return
                rejected = sum(any(overlap(load(i)['log']) for i in range(k*WIDTH,(k+1)*WIDTH))
                               for k in range(end))
                start,end = end,CFG['families']+rejected
            except BaseException:
                lease.stop.touch()
                raise
    lease.pulse(stage='played',raw=end*WIDTH)


def main(action):
    global binding
    if action=='status':
        print(read(BASE/'status.json') if (BASE/'status.json').exists() else 'idle')
        return
    if action=='pause':
        (BASE/'STOP').touch()
        return
    require(action in ('run','verify','smoke'),'action')
    setup()
    if action=='smoke':
        p = Position.from_dict(read(RUNS/'e0-v1/cases.json')['roots'][0]['position'])
        for name in searchers:
            for n in CFG['budgets']:
                d = TRIAL.measure(p,None,searchers[name],'simd-native',dict(max_nodes=n))
                r = TRIAL.audit_decision(p.to_dict(),dict(arm='simd-native',**d),dict(max_nodes=n),
                                         portable[name],native,name=name)
                print(name,n,r['nodes'],r['completed_depth'])
        return
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty checkout')
    binding = dict(revision=revision,config=CFG,models=native['models'],library=native['library'],python=sys.version)
    if action=='run':
        with Session(BASE,fingerprint(binding),CFG['seconds']) as lease:
            if prepare(lease):
                run(lease)
    else:
        require(read(BASE/'status.json')['state']=='completed','incomplete')
        prepare(None)
        n = len(list(BASE.glob('game-*.json')))
        with mp.get_context('fork').Pool(len(CFG['cores'])) as pool:
            summary = summarize(pool.map(analyze,range(n),chunksize=1))
        out = BASE/'summary.json'
        if out.exists():
            require(summary==read(out),'summary changed')
        else:
            _write(out,summary)
        print('verified',n,summary['results'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
