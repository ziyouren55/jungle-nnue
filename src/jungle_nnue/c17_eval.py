"""Frozen C17 internal screen. Resume only complete games. Audit independently."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing.util import Finalize
import multiprocessing as mp
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

from . import playground_simd as assets
from .c12_session import Session
from .c15_collect import ROOT, checked, reference, sources
from .c15_metrics import family
from .c17_coverage import history_file
from .c17_short_train import BASE as COVER, immutable
from .engine.game import Game
from .engine.mode_search import ModeSearch
from .engine.profiles import SearchProfile, HASH, digest
from .engine.rules import Move, Position, Rules, adjudicate
from .engine.verification import replay
from .restart_matches import _write

read = assets.read
CFG_PATH = ROOT/'configs/experiments/rl-c17/short-train.json'
CFG = read(CFG_PATH)
EV = CFG['evaluation']
CORES = CFG['prospective_budget']['cores']
PAIRS = EV['comparisons']
WIDTH = 2*len(PAIRS)
PROFILE = SearchProfile('eval', HASH, nodes=EV['nodes'])
FIT = COVER.parent/'fit-v1'
BASE = COVER.parent/'internal-v2'
RUNNERS, PORTABLE = {}, {}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def setup():
    global NATIVE, BOOK, IDENTITIES
    require(EV['backend']==HASH and EV['primary']==PAIRS[0] and not EV['external_matches'], 'scope')
    require(reference(FIT/'models.json')['sha256']=='782b9ecfa6e666f1d8523dd97c459d124ff50b81c1048987cb0741ead27c9f4a',
            'frozen roster changed')
    fit = read(FIT/'protocol.json')
    status = read(FIT/'status.json')
    require(status['state']=='completed' and status['identity']==digest(fit)
            and not fit['smoke'] and fit['config']==reference(CFG_PATH), 'fit protocol')
    NATIVE = assets.frozen_binding(ROOT,HASH,'M1')
    require(NATIVE['models']['M1']['source']==CFG['start_model'] and NATIVE['library']==fit['library'], 'baseline')
    roster = read(FIT/'models.json')
    require(set(roster)==set(CFG['arms']), 'training arms')
    for name, item in roster.items():
        prov = item['provenance']
        require(prov['binding']==digest([status['identity'],name]) and prov['step']==24 and
                prov['start']==CFG['start_weights_sha256'] and item==read(FIT/name/'result.json'), 'training binding')
        NATIVE['models'][name] = {k:item[k] for k in ('source','artifact')}
        NATIVE['unsafe_columns'][name] = item['unsafe']
    names = ['M1',*roster]
    for name in names:
        for ref in NATIVE['models'][name].values():
            checked(ref)
    IDENTITIES = {n:assets.expected_identity(NATIVE,'avx2',n) for n in names}
    BOOK = read(checked(EV['openings']))['games']
    require(len(BOOK)==EV['families']+EV['reserve_families'], 'book size')
    for op in BOOK:
        states = replay(op['log'])
        require(len(states)==17 and not op['log']['result'] and states[0]['ply']==0
                and states[0]['rules']==Rules().to_dict(), 'book rules')
    return dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                config=reference(CFG_PATH), roster=reference(FIT/'models.json'), profile=PROFILE.as_dict(),
                identities=IDENTITIES, sources=sources(), python=sys.version, library=NATIVE['library'])


def init_search():
    engines = []
    for n, identity in IDENTITIES.items():
        model = assets.evaluator(ROOT,NATIVE,n)
        engines.append(model)
        RUNNERS[n] = ModeSearch(PROFILE,assets.make_searcher(model,HASH),identity)
    Finalize(None,lambda:[ev.close() for ev in engines],exitpriority=10)


def init_portable():
    for n in IDENTITIES:
        ref = NATIVE['models'][n]['source']
        PORTABLE[n] = assets.portable_model(str(ROOT),ref['path'],ref['sha256'])


def validate(state, turn, actor):
    require(turn['actor']==actor and turn['result']['stop_reason']!='time_budget', 'actor/clock')
    assets.audit_bound(state,turn,PROFILE.limits,PORTABLE[actor],IDENTITIES[actor],
                       512-len(NATIVE['unsafe_columns'][actor]))


def smoke():
    setup()
    init_search()
    init_portable()
    for n in IDENTITIES:
        p = Game.replay(BOOK[0]['log']).position
        decision = RUNNERS[n].decide(p)['main']
        validate(p.to_dict(),dict(actor=n,**decision),n)
        print(n,decision['result']['completed_depth'],flush=True)


def init(queue,mode):
    os.sched_setaffinity(0,{queue.get()})
    if mode=='search':
        init_search()


def workers(mode):
    ctx = mp.get_context('fork')
    queue = ctx.Queue()
    for cpu in CORES:
        queue.put(cpu)
    return ProcessPoolExecutor(len(CORES),mp_context=ctx,initializer=init,initargs=(queue,mode))


def prepare(binding, lease=None):
    global BLOCKED, ID
    path = BASE/'protocol.json'
    if path.exists():
        proto = read(path)
        require(proto['binding']==binding,'evaluation binding changed')
        BLOCKED = set(read(checked(proto['blocked'])))
    else:
        require(lease is not None, 'missing eval protocol')
        for ref in read(checked(CFG['coverage_receipt']))['evidence']:
            checked(ref)
        source = read(COVER/'source-protocol.json')
        # Rebuild real history independently of the reservation mask.
        old = read(ROOT/'artifacts/runs/rl-c15/collect-v1/protocol.json')['history_inputs']
        BLOCKED = {hashlib.sha256(v.encode()).hexdigest() for v in read(checked(old[1]))}
        for ref in old[3:]:
            BLOCKED.update(family(Position.from_dict(s))
                           for s in replay(read(checked(ref))['data']['log'])[9:])
        reserved = {family(Position.from_dict(s)) for op in BOOK for s in replay(op['log'])[9:]}
        refs = read(checked(EV['collection_records']))
        games = [r for r in source["history_inputs"]+refs if Path(r['path']).name.startswith(('case-','game-'))]
        require(len(games)==320+512+128+4096, 'trajectory coverage')
        with workers('history') as pool:
            for i,keys in enumerate(pool.map(history_file,games,chunksize=4),1):
                BLOCKED.update(keys)
                if i==832:
                    require(BLOCKED | reserved == set(read(checked(source['blocked']))),
                            'historical reconstruction differs')
                if i%64==0 and lease.pulse(stage='history',done=i,total=len(games)):
                    return False
        _write(BASE/'blocked.json',sorted(BLOCKED))
        proto = dict(binding=binding,blocked=reference(BASE/'blocked.json'))
        immutable(path,proto)
    ID = digest(proto)
    return True


def seats(i):
    k,j = divmod(i,WIDTH)
    pair = PAIRS[j//2]
    return pair if (k+j)%2==0 else pair[::-1]


def path(i):
    return BASE/f'game-{i:04}.json'


def load(i):
    packet = read(path(i))
    d = packet['data']
    require(packet['sha256']==digest(d) and d['id']==i and d['run']==ID and d['seats']==seats(i),
            'game identity')
    return d


def collision(states):
    return any(family(Position.from_dict(s)) in BLOCKED for s in states[9:])


def play(i):
    game = Game.replay(BOOK[i//WIDTH]['log'])
    start = time.monotonic()
    players = seats(i)
    turns = []
    while not adjudicate(game.position):
        if (BASE/'STOP').exists():
            return
        if time.monotonic()-start>120:
            raise TimeoutError('game watchdog')
        actor = players[int(game.position.side==-1)]
        d = RUNNERS[actor].decide(game.position)['main']
        turns.append(dict(actor=actor,**d))
        game.push(Move(*d['result']['move']))
    log = game.to_dict()
    data = dict(id=i,run=ID,seats=players,log=log,turns=turns,overlap=collision(replay(log)),
                elapsed=time.monotonic()-start,cpu=sorted(os.sched_getaffinity(0)))
    require(data['elapsed']<=120,'game timeout')
    _write(path(i),dict(data=data,sha256=digest(data)))


def batch(lease):
    first, end, accepted = 0, EV['families'], []
    with workers('search') as pool:
        try:
            while first<end:
                require(end<=len(BOOK),'reserve exhausted')
                tasks = set()
                for i in range(first*WIDTH,end*WIDTH):
                    if path(i).exists():
                        load(i)
                    else:
                        tasks.add(pool.submit(play,i))
                while tasks:
                    done,tasks = wait(tasks,timeout=1,return_when=FIRST_COMPLETED)
                    for job in done:
                        job.result()
                    if lease.pulse(stage='games',done=len(list(BASE.glob('game-*.json'))),total=end*WIDTH):
                        return
                accepted.extend(k for k in range(first,end)
                                if not any(load(i)['overlap'] for i in range(k*WIDTH,(k+1)*WIDTH)))
                first,end = end,end+EV['families']-len(accepted)
                if lease.pulse(stage='pairing',accepted=len(accepted),raw=first*WIDTH):
                    return
        except BaseException:
            lease.stop.touch()
            raise
    immutable(BASE/'accepted.json',accepted)


def audit(i):
    d = load(i)
    log = d['log']
    states = replay(log)
    op = BOOK[i//WIDTH]['log']
    off = EV['opening_plies']
    require(log['initial']==op['initial'] and log['moves'][:off]==op['moves'] and log['result']
            and len(d['turns'])==len(states)-1-off and len(d['cpu'])==1 and d['cpu'][0] in CORES
            and d['overlap']==collision(states) and 0<d['elapsed']<=120,'game audit')
    for j,t in enumerate(d['turns'],off):
        state = states[j]
        validate(state,t,seats(i)[int(state['side']==-1)])
        require(t['result']['move']==log['moves'][j]['move'],'actual move')
    a,b = PAIRS[i%WIDTH//2]
    side = 1 if seats(i)[0]==a else -1
    return dict(id=i, family=i//WIDTH, overlap=d['overlap'], side=side, turns=len(d['turns']),
                outcome=side*log['result']['winner'], reason=log['result']['reason'], ref=reference(path(i)))


def summarize(rows):
    n = len(rows)
    require(n%WIDTH==0 and [r['id'] for r in rows]==list(range(n)), 'incomplete families')
    accepted = [k for k in range(n//WIDTH) if not any(r['overlap'] for r in rows[k*WIDTH:(k+1)*WIDTH])]
    require(accepted==read(BASE/'accepted.json') and len(accepted)==EV['families'] and
            accepted[-1]==n//WIDTH-1,'family exclusion')
    idx = np.random.default_rng(EV['bootstrap_seed']).integers(0,len(accepted),(20000,len(accepted)))
    comparisons = []
    for j,pair in enumerate(PAIRS):
        vals = np.array([[rows[k*WIDTH+j*2+s]['outcome'] for s in range(2)] for k in accepted])
        scores = (vals.mean(axis=1)+1)/2
        comparisons.append(dict(pair=pair,wdl=[int((vals==v).sum()) for v in (1,0,-1)],
                                score=float(scores.mean()),ci95=np.quantile(scores[idx].mean(1),[.025,.975]).tolist()))
    return dict(identity=ID,accepted=accepted,raw=n,valid=len(accepted)*WIDTH,
                decisions=sum(r['turns'] for r in rows),comparisons=comparisons)


def main(action):
    if action=='smoke':
        return smoke()
    require(action in ('run','verify'),'unknown action')
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty checkout')
    binding = setup()
    if action=='run':
        with Session(BASE,digest(binding),CFG['prospective_budget']['internal_evaluation_activity_seconds']-137) as lease:
            if prepare(binding,lease):
                batch(lease)
    if read(BASE/'status.json')['state']!='completed':
        return
    if action=='verify':
        prepare(binding)
    init_portable()
    with workers('audit') as pool:
        rows = list(pool.map(audit,range(len(list(BASE.glob('game-*.json')))),chunksize=1))
    summary = summarize(rows)
    immutable(BASE/'records.json',rows)
    summary['records'] = reference(BASE/'records.json')
    immutable(BASE/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
