"""Paired E0 / SIMD / Misty-T100 screen. Linux fork, one lane per physical core."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import nullcontext
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

from .engine_simd_trial import SimdTrial, ROOT, read, require
from .engine_baseline import evaluators
from .engine.benchmark import decide, audit
from .engine.game import Game
from .engine.rules import Move, Position, adjudicate
from .engine.verification import replay
from .engine.native_misty import Misty, parse_reply, fen
from .restart_matches import make_openings, _family, _write, _binding
from .c12_session import Session

RUNS = ROOT/'artifacts/runs/engine-search'
BASE = RUNS/'v2-baseline-v1'
CONFIG = ROOT/'configs/experiments/engine-search/v2-baseline.json'
CFG = read(CONFIG)
LIMIT = dict(time_limit=CFG['seconds_per_move'])
TIER = read(ROOT/'configs/experiments/misty-scale-v1.json')['tiers']['Misty-T100']
BINARY = read(ROOT/'configs/experiments/engine-search/e0.json')['misty']
PAIRS = [('simd','misty'), ('e0','misty'), ('simd','e0')]
TRIAL = SimdTrial()


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def setup():
    global protocol, fast, portable, searcher, binary
    protocol = read(RUNS/'simd-v2/protocol.json')
    ref = protocol['models']['M1']
    require(ref['source'] == read(RUNS/'e0-v1/cases.json')['players']['M1'], 'M1 mismatch')
    protocol['models'] = {'M1': ref}
    for item in (protocol['library'], protocol['baseline_library'], ref['artifact']):
        _binding(ROOT, item)
    binary = _binding(ROOT, BINARY)
    fast, portable = evaluators(ROOT, {'M1': ref['source']})
    searcher = TRIAL.load(protocol)[1]['M1']
    require(searcher.identity['simd_backend'] == 'avx2', 'AVX2 unavailable')


def openings():
    prior = RUNS/'e6-h0-v1'
    blocked = set(read(prior/'blocked.json'))
    for folder in (prior, RUNS/'e6-m1-v1'):
        for item in read(folder/'openings.json')['games']:
            blocked.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
        for path in sorted(folder.glob('game-*.json')):
            blocked.update(_family(Position.from_dict(s)) for s in replay(read(path)['log'])[9:])
    games = make_openings(dict(opening_seed=CFG['seed'], opening_plies=16,
                               opening_count=CFG['families']+CFG['reserve']), blocked)['games']
    return games, blocked


def sides(i):
    a, b = PAIRS[(i//2)%3]
    return (a,b) if (i+i//6)%2 == 0 else (b,a)


def path(i):
    return BASE/f'game-{i:03}.json'


def start_lane(queue):
    os.sched_setaffinity(0, {queue.get()})


def play(i):
    players = sides(i)
    game = Game.replay(book[i//6]['log'])
    turns = []
    err = BASE/f'misty-{i}-{time.time_ns()}.stderr'
    with (Misty(binary, err) if 'misty' in players else nullcontext()) as m:
        while adjudicate(game.position) is None:
            if (BASE/'STOP').exists():
                return
            p = game.position
            actor = players[int(p.side == -1)]
            if actor == 'misty':
                d = dict(result=m.choose(p,TIER))
            elif actor == 'simd':
                d = TRIAL.measure(p,None,searcher,'simd-native',LIMIT)
                d['arm'] = 'simd-native'
            else:
                d = decide(p,fast['M1'],LIMIT)
            require(d['result']['completed_depth'] > 0, 'zero depth')
            game.push(Move(*d['result']['move']))
            turns.append(dict(actor=actor, **d))
        item = dict(run=identity, id=i, sides=list(players), log=game.to_dict(), turns=turns,
                    handshake=m.handshake if m else [], cpu=sorted(os.sched_getaffinity(0)))
    check(item,i,False)
    item['overlap'] = any(_family(Position.from_dict(s)) in blocked for s in replay(item['log'])[9:])
    _write(path(i),dict(data=item, sha256=fingerprint(item)))
    return i


def check(item,i,full):
    log = item['log']
    opening = book[i//6]['log']
    off = len(opening['moves'])
    states = replay(log)
    require(item['run']==identity and item['id']==i and item['sides']==list(sides(i))
            and log['initial']==opening['initial'] and log['moves'][:off]==opening['moves']
            and log['result'] and len(item['turns']) == len(states)-1-off, 'game binding')
    if 'misty' in sides(i):
        require('id name MistyJungle 0.0.7' in item['handshake'], 'wrong opponent')
    for j,d in enumerate(item['turns'],off):
        state = states[j]
        p = Position.from_dict(state)
        r = d['result']
        actor = sides(i)[int(p.side==-1)]
        require(d['actor']==actor and log['moves'][j]['move']==r['move'] and
                r['completed_depth']>0 and 0<=r['seconds']<30, 'bad turn')
        if actor == 'misty':
            parsed = parse_reply(r['response_lines'],p,TIER)
            require(all(r[k]==v for k,v in parsed.items()) and r['request_fen']==fen(p)
                    and r['request_go']=='go depth 24 movetime 100 nodes 200000 noise 0 seed 1729'
                    and r['reps_supplied'] is False, 'bad Misty reply')
        elif full:
            if actor == 'simd':
                require(d['arm']=='simd-native','backend')
                TRIAL.audit_decision(state,d,LIMIT,portable['M1'],protocol)
            else:
                audit(state,d,LIMIT,portable['M1'])
    if full:
        require(item['overlap']==any(_family(Position.from_dict(s)) in blocked
                                     for s in states[9:]), 'collision')


def load(i):
    rec = read(path(i))
    item = rec['data']
    require(fingerprint(item)==rec['sha256'] and item['run']==identity and item['id']==i,'binding')
    return item


def run(lease):
    ctx = mp.get_context('fork')
    queue = ctx.Queue()
    cores = CFG['cores']
    for core in cores:
        queue.put(core)
    with ProcessPoolExecutor(len(cores), mp_context=ctx, initializer=start_lane,
                             initargs=(queue,)) as pool:
        start, end = 0, CFG['families']
        while start < end:
            require(end<=len(book),'reserves exhausted')
            pending = {pool.submit(play,i) for i in range(start*6,end*6) if not path(i).exists()}
            try:
                while pending:
                    done,pending = wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                    if lease.pulse(stage='games', done=len(list(BASE.glob('game-*.json'))), total=end*6):
                        return
            except BaseException:
                lease.stop.touch()
                raise
            accepted = [k for k in range(end) if not any(load(i)['overlap'] for i in range(k*6,k*6+6))]
            start,end = end,end+CFG['families']-len(accepted)
    _write(BASE/'accepted.json',accepted)
    lease.pulse(stage='played')


def main(action):
    global identity, book, blocked
    if action == 'pause':
        (BASE/'STOP').touch()
        return
    if action == 'status':
        print(read(BASE/'status.json') if (BASE/'status.json').exists() else 'idle')
        return
    require(action in ('run','smoke','verify'), 'action')
    setup()
    if action=='smoke':
        p = Position.from_dict(read(RUNS/'e0-v1/cases.json')['roots'][0]['position'])
        audit(p.to_dict(),decide(p,fast['M1'],LIMIT),LIMIT,portable['M1'])
        d = TRIAL.measure(p,None,searcher,'simd-native',LIMIT)
        TRIAL.audit_decision(p.to_dict(),dict(arm='simd-native',**d),LIMIT,portable['M1'],protocol)
        with Misty(binary,RUNS/f'smoke-{time.time_ns()}.stderr') as m:
            print(m.choose(p,TIER)['request_go'])
        return
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty checkout')
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    book,blocked = openings()
    binding = dict(revision=revision,config=CFG,openings=book,misty=BINARY,tier=TIER,
                   model=protocol['models']['M1'],library=protocol['library'],python=sys.version)
    identity = fingerprint(binding)
    dest = BASE/'protocol.json'
    if dest.exists():
        require(read(dest)==binding,'protocol changed')
    if action=='run':
        with Session(BASE,identity,CFG['seconds']) as lease:
            if not dest.exists():
                _write(dest,binding)
            run(lease)
    else:
        require(dest.exists() and read(BASE/'status.json')['state']=='completed','incomplete')
        for i in range(len(list(BASE.glob('game-*.json')))):
            check(load(i),i,True)
            print('verified',i,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
