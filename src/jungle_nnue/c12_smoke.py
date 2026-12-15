"""Paired C12 collection smoke only. No formal training or rating data."""
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, wait
from .c11_prepare import ROOT, BASE as C11, PARENT, committed_config
from .c3_rollouts import (read, bound, evaluators, audit_record, run_lane,
                          _binding, _write, make_openings)
from .c12_session import Session

CONFIG = ROOT/'configs/experiments/rl-c12/smoke.json'
CFG = read(CONFIG)
BASE = ROOT/CFG['output']
GAMES = BASE/'games'


def inventory():
    roster = read(C11/'protocol/roster.json')
    players = {'H0': PARENT['model'], 'M1': roster['MC-1730']}
    if players['M1']['sha256'] != CFG['model'] or players['H0'] != roster['H0']:
        raise ValueError('unexpected roster')
    openings = make_openings(CFG)['games']
    tasks = []
    for i in range(len(openings)):
        for color in (0, 1):
            for source in players:
                names = ['H0','H0']
                names[color] = source
                tasks.append(dict(id=f'{source}-{i}-{color}', players=names,
                                  producer=color, opening=i, nodes=CFG['nodes']))
    return players, openings, tasks


def collect():
    committed_config(ROOT, CONFIG)
    players, openings, tasks = inventory()
    cpus = CFG['workers']
    if not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError('worker CPUs unavailable')
    identity = dict(config=bound(ROOT,CONFIG), players=players, code=[
        bound(ROOT, ROOT/'src/jungle_nnue'/name) for name in
        ('c12_session.py','c12_smoke.py','c3_rollouts.py','engine/optimized_search.py')])
    with Session(GAMES, identity, CFG['seconds']) as run:
        path = GAMES/'schedule.json'
        schedule = dict(openings=openings, tasks=tasks, players=players)
        if path.exists() and read(path) != schedule:
            raise ValueError('changed opening or assignment')
        if not path.exists():
            _write(path, schedule)
        receipt = GAMES/'verified.json'
        verified = read(receipt) if receipt.exists() else {}
        for item in verified.values():
            _binding(ROOT, item)
        pending = [t for t in tasks if not (GAMES/(t['id']+'.json')).exists()]
        print('pending', len(pending), 'reusing', len(tasks)-len(pending), flush=True)
        run.pulse(saved=len(tasks)-len(pending), expected=len(tasks))
        if pending:
            with ProcessPoolExecutor(max_workers=len(cpus),
                    mp_context=multiprocessing.get_context('fork')) as pool:
                jobs = [pool.submit(run_lane, ROOT, GAMES, pending[i::len(cpus)], openings,
                                    players, PARENT, cpu, time.time()+run.remaining())
                        for i,cpu in enumerate(cpus)]
                while jobs:
                    done, jobs = wait(jobs, timeout=1)
                    for job in done:
                        job.result()
                    run.pulse(saved=sum((GAMES/(t['id']+'.json')).exists() for t in tasks),
                              lanes=len(jobs))
        _, portable = evaluators(ROOT, players)
        for t in tasks:
            p = GAMES/(t['id']+'.json')
            if not p.exists():
                if run.stop.exists():
                    continue
                raise RuntimeError('incomplete '+str(p))
            record = read(p)
            audit_record(record, t, openings[t['opening']]['log'], portable)
            if record['status'] != 'terminal':
                raise ValueError('unfinished record')
            verified[t['id']] = bound(ROOT,p)
            _write(receipt, verified)
            run.pulse(verified=len(verified))
        print('verified', len(verified), 'of', len(tasks))


if __name__ == '__main__':
    collect()
