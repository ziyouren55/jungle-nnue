"""Numerics and restoration gate for the J30 path builds."""
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from jungle_nnue.engine.experimental_paths import open_search, raw_views
from jungle_nnue.engine.native_accumulator import NativeAccumulator
from jungle_nnue.engine.rules import initial_position, play, Move, Position
from .benchmark import ROOT, LABELS, OLD, BUDGETS, ref_game, read, save, engine, signature, require


def trajectories(samples):
    for row in samples:
        p = initial_position()
        series = []
        t = row['pos']['ply']
        for i, m in enumerate(row['moves'], 1):
            p = play(p, Move(*m))
            if i == t:
                require(p == Position.from_dict(row['pos']), 'wrong position')
            if i >= t-3:
                series.append(p)
        yield series
        yield [replace(q, board=tuple(q.board[i//7*7+6-i%7] for i in range(63))) for q in series]


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('invalid call accepted')


def interruptions(eng, pos):
    expected = signature(eng.search(pos, max_nodes=1024).to_dict())
    rejects(lambda: eng.search(pos, max_nodes=0))
    rejects(lambda: eng.search(pos, tt_capacity=-1))
    rejects(lambda: eng.search(pos, time_limit=float('nan')))
    records = []
    for reason in ('cancelled', 'time_budget', 'cancelled'):
        started = time.perf_counter()
        if reason == 'time_budget':
            d = eng.search(pos, time_limit=.006).to_dict()
        else:
            delay = .01 if records else 0.
            d = eng.search(pos, cancel=lambda: time.perf_counter()-started >= delay).to_dict()
        require(d['stop_reason']==reason and d['cache_stats']['restored'], (reason, d['stop_reason']))
        if len(records) == 2:
            require(d['nodes']>0, 'late cancellation did not enter tree')
        require(signature(eng.search(pos,max_nodes=1024).to_dict())==expected, 'contaminated next search')
        records.append(dict(reason=reason, nodes=d['nodes'], restored=True))
    return records


def test_model(plan, label, lines):
    baseline = engine(plan, label, 'A')
    a = open_search(ROOT, plan['models'], label, probe=plan['libs']['A'])
    b = engine(plan, label, 'B')
    counts = Counter()
    checksums = [hashlib.sha256(), hashlib.sha256()]
    try:
        for series in lines:
            stacks = [NativeAccumulator(e.evaluator, series[0], capacity=len(series)) for e in (a,b)]
            def check(p, action):
                ref = baseline.evaluator.trace(p)
                traces = [st.trace() for st in stacks]
                require(traces[0] == traces[1] == ref, (label,p.ply,action,'trace'))
                buffers = [raw_views(st) for st in stacks]
                require(buffers[0] == buffers[1], (label,p.ply,action,'raw'))
                for h, data in zip(checksums, buffers):
                    h.update(data)
                counts[action] += 1
            check(series[0], 'initial')
            for p in series[1:]:
                for st in stacks:
                    st.push(p)
                counts['captures'] += int(p.no_capture == 0)
                check(p,'push')
            for p in series[-2::-1]:
                for st in stacks:
                    require(st.pop()==p,'unmake')
                check(p,'pop')
            for st in stacks:
                require(st.stats()['restored'], 'stack')
                st.close()
        # Also exercise lazy, unobserved parent frames and native errors.
        p = initial_position()
        for e in (a,b):
            st = NativeAccumulator(e.evaluator,p,capacity=2)
            rejects(st.pop)
            rejects(lambda: st.push(p))
            st.push(play(p,Move(*plan['roots'][0]['moves'][0])))
            rejects(lambda: st.push(p))
            st.pop()
            require(st.trace()==baseline.evaluator.trace(p), 'failed push rollback')
            st.close()
            rejects(lambda: raw_views(st))
        aborts = {tag:interruptions(e,p) for tag,e in [('A',baseline),('B',b)]}
        for line in lines[::2]:
            stacks = [NativeAccumulator(e.evaluator,line[0]) for e in (a,b)]
            for st in stacks:
                for q in line[1:]:
                    st.push(q)
            require(raw_views(stacks[0])==raw_views(stacks[1]), 'lazy mismatch')
            require(stacks[1].stats()['frames_ready']==1, 'B recursed')
            counts['mirror_refreshes'] += stacks[0].stats()['mirror_refreshes']
            for st in stacks:
                for _ in line[1:]:
                    st.pop()
                require(st.stats()['restored'], 'lazy stack')
                st.close()
            counts['lazy'] += 1
        require(counts['captures'] and counts['mirror_refreshes'], 'missing capture or mirror coverage')
        return dict(label=label, counts=dict(counts), raw_hashes=[h.hexdigest() for h in checksums],
                    exact=True, interrupts=aborts, safe=sum(a.columns))
    finally:
        for e in (baseline,a,b):
            e.evaluator.close()


def sparse_roots(plan):
    """Hold out a second set of negative-side endgames, separate from the timing pool."""
    used = {r['family'] for r in plan['roots']}
    extra = []
    for r in map(json.loads, (OLD/'review/external.jsonl').read_text().splitlines()):
        if r['side'] != -1 or r['family'] in used:
            continue
        xy = [ord(c)-33 for c in r['moves']]
        t = len(xy)//2 - 3
        if t%2 == 0:
            t -= 1
        board = list(initial_position().board)
        for i in range(t):
            a,b = xy[2*i:2*i+2]
            board[b],board[a] = board[a],0
        if sum(bool(pc) for pc in board)>6:
            continue
        g = ref_game(OLD/'raw/external',r['key'],r['sha'])
        p = initial_position()
        for m in g['moves'][:t]:
            p = play(p, Move(*m))
        require(list(p.board)==board and p.side==-1,'sparse position')
        extra.append(dict(family=r['family'],key=r['key'],sha=r['sha'],pos=p.to_dict(),
                          moves=g['moves'][:t+3]))
        used.add(r['family'])
        if len(extra)==12:
            break
    require(len(extra)==12,'sparse endgames')
    return extra


def extra_search(plan, label, samples):
    a,b = [engine(plan,label,m) for m in 'AB']
    results = []
    try:
        for r in samples:
            pos = Position.from_dict(r['pos'])
            for budget in BUDGETS:
                pair = [eng.search(pos,max_nodes=budget).to_dict() for eng in (a,b)]
                require(signature(pair[0])==signature(pair[1]), ('sparse mismatch',label,r['family']))
                results.append(dict(family=r['family'],budget=budget,A=pair[0],B=pair[1]))
        return results
    finally:
        a.evaluator.close()
        b.evaluator.close()


def main(folder):
    plan = read(folder/'plan.json')
    extra = sparse_roots(plan)
    save(folder/'sparse-roots.json',extra)
    lines = list(trajectories(plan['roots']+extra))
    results = []
    for label in LABELS:
        report = test_model(plan,label,lines)
        save(folder/f'endgames-{label}.json.gz',extra_search(plan,label,extra))
        results.append(report)
        print(label, report['counts'], flush=True)
    save(folder/'numeric.json', results)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

