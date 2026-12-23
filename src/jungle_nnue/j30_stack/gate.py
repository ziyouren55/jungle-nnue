"""Trace, fixed-node, restoration and failure-path gates for the Stack experiment."""
from collections import Counter
from dataclasses import replace
import multiprocessing as mp
import time

import numpy as np

from jungle_nnue.engine.rules import Position, Move, play, legal_moves
from jungle_nnue.j30.numerics import trajectories
from jungle_nnue.j30_int.base import REF, ROOT, MODELS, q16, sha, dump, read, require, seal
from jungle_nnue.j30_int.gate import cached
from jungle_nnue.j30_int.native import Stack as FullStack
from jungle_nnue.j30_int.verify import refused, oracle_data, cancellation
from .build import CAP, LABELS, PATHS, OUT, HERE, compile_all
from .native import Stack, Evaluator, make, validate


def blocks():
    """Rat enters a river along/across a jump line. Include both ranks and horizontal mirrors."""
    for a, b, src, dst in [(15, 22, 21, 24), (21, 22, 15, 43)]:
        for piece in (-6, -7):
            for flip in (False, True):
                def coord(i):
                    return i//7*7+6-i%7 if flip else i
                x, y, u, v = map(coord, (a, b, src, dst))
                board = [0]*63
                board[u], board[v], board[x] = piece, 3, 1
                p = Position(tuple(board))
                q = play(p, Move(x, y))
                require(Move(u, v) in legal_moves(replace(p, side=-1)) and
                        Move(u, v) not in legal_moves(q), 'jump blocker')
                yield p, q


def trace_gate(args):
    plan, label = args
    full = make(plan, label, 'FULL', 'check')
    engines = {(m, v): make(plan, label, m, v) for m in PATHS[1:] for v in ('check', 'speed')}
    work = {m+'-'+v: Counter() for m, v in engines}
    n = Counter()
    examples = []
    codes, _ = q16.load_arrays(MODELS/label)

    def stacks(pos):
        return {k: Stack(e.evaluator, pos, 10) for k, e in engines.items()}

    def compare(active, pos, action):
        base = FullStack(full.evaluator, pos)
        reference = base.trace()
        base.close()
        raw = np.stack([codes[ids].sum(0, dtype=np.int64) for ids in reference['views']])
        for (m, v), st in active.items():
            require(st.positions[-1] == pos, 'frame position')
            # Trace before raw. A diagnostic query must not prime the performance stack.
            trace = st.trace()
            require(trace == reference, (label, action, m, v, [k for k in trace if trace[k] != reference[k]]))
            if v == 'check':
                require(np.array_equal(st.raw(), raw), (m, action, 'int64'))
        n[action] += 1
        return reference

    def finish(active):
        for (m, v), st in active.items():
            s = st.stats()
            require(s['restored'] and s['pushes'] == s['pops'], 'unrestored stack')
            work[m+'-'+v].update({k: x for k, x in s.items() if k != 'by_view'})
            st.close()

    for j, line in enumerate(trajectories(REF['roots'])):
        active = stacks(line[0])
        # The first evaluation happens at the leaf. All earlier frames start cold.
        for a, p in zip(line, line[1:]):
            diff = [i for i, (x, y) in enumerate(zip(a.board, p.board)) if x != y]
            n['capture'] += int(p.no_capture == 0)
            n['jump'] += int(abs(diff[0]-diff[1]) not in (1, 7))
            for st in active.values():
                st.push(p)
        compare(active, line[-1], 'leaf')
        for i in range(len(line)-2, -1, -1):
            for st in active.values():
                require(st.pop() == line[i], 'undo')
            compare(active, line[i], 'undo')
            if i == 0 or i == len(line)-2:
                other = next((play(line[i], m) for m in legal_moves(line[i])
                              if play(line[i], m) != line[i+1]), None)
                if other:
                    for st in active.values():
                        st.push(other)
                    compare(active, other, 'sibling')
                    for st in active.values():
                        st.pop()
                    compare(active, line[i], 'sibling_undo')
        # Known ancestor, cold intermediate nodes.
        for p in line[1:]:
            for st in active.values():
                st.push(p)
        compare(active, line[-1], 'forward')
        for st in active.values():
            for _ in line[1:]:
                st.pop()
        finish(active)
    for p, q in blocks():
        active = stacks(p)
        first = compare(active, p, 'before_block')
        for st in active.values():
            st.push(q)
        after = compare(active, q, 'blocked')
        for st in active.values():
            st.pop()
        require(compare(active, p, 'unblocked') == first, 'undo blocker')
        for i in range(2):
            require(first['mirrored'][i] == after['mirrored'][1-i], 'unexpected mirror')
            removed = set(first['views'][i])-set(after['views'][1-i])
            require(any(k >= 1008 for k in removed), 'missing jump relation')
        examples.append(dict(before=p.to_dict(), after=q.to_dict(), before_ids=first['views'],
                             after_ids=after['views']))
        finish(active)
    require(n['leaf'] == 312 and n['blocked'] == 8 and min(n[k] for k in ('jump','capture','sibling')),
            'trajectory coverage')
    for key in ('LOCAL-check', 'LOCAL-speed'):
        require(all(work[key][k] > 0 for k in ('backward','middle_forward','mirror_boundary','leaf_forward','ready')),
                'missing coverage '+key)
    root = Position.from_dict(REF['roots'][0]['pos'])
    for (mode, variant), engine in engines.items():
        st = Stack(engine.evaluator, root, 2)
        refused(st.pop)
        refused(lambda: st.push(root))
        st.push(play(root, legal_moves(root)[0]))
        refused(lambda: st.push(root))
        st.pop()
        st.trace()
        s = st.stats()
        refused(lambda: validate(dict(s, copy_bytes=s['copy_bytes']+1), mode))
        st.close()
        refused(st.trace)
        if variant == 'speed':
            before = engine.search(root, max_nodes=CAP).to_dict()
            engine.evaluator.close()
            refused(lambda: engine.search(root, max_nodes=CAP))
            other = make(plan, LABELS[1-LABELS.index(label)], mode)
            other.search(root, max_nodes=CAP)
            other.evaluator.close()
            fresh = make(plan, label, mode)
            require(q16.semantic(fresh.search(root, max_nodes=CAP).to_dict()) == q16.semantic(before), 'reload')
            fresh.evaluator.close()
        engine.evaluator.close()
    full.evaluator.close()
    lib = plan['build']['libs']['LOCAL-speed']
    pin = plan['old']['pins'][label]
    refused(lambda: Evaluator(label,'LOCAL','0'*64,lib,False))
    for bad in [plan['build']['libs']['LAST-speed'], plan['old']['build']['libs']['avx2-speed']]:
        refused(lambda: Evaluator(label,'LOCAL',pin,dict(lib, path=bad['path'], sha256=bad['sha256']),False))
    refused(lambda: Evaluator(label,'LOCAL',pin,dict(lib, diagnostic=True),True))
    return dict(label=label, counts=n, work=work, blockers=examples, negative_tests=True, reload=True)


def search_gate(args):
    plan, label, mode, variant, offset = args
    eng = make(plan, label, mode, variant)
    oracle = oracle_data(plan['old'], label, CAP)['rows']
    rows, interrupts = [], []
    for i in range(offset, 156, 4):
        pos = Position.from_dict(REF['roots'][i]['pos'])
        d = eng.search(pos, max_nodes=CAP).to_dict()
        expected = oracle[i]['semantic_sha256']
        if q16.semantic(d) != expected:
            seal(OUT/'failures'/f'{label}-{mode}-{variant}-{i}-{time.time_ns()}.json',
                 dict(pos=pos.to_dict(), actual=d, expected=oracle[i]))
            raise ValueError((label, mode, variant, i, 'search drift'))
        rows.append(dict(index=i, semantic=expected, nodes=d['nodes'], evals=d['evaluations'],
                         stats=d['cache_stats'], sample=d if i in (0,144) else None))
        if i == 0:
            interrupts = cancellation(eng, pos, CAP, expected)
    eng.evaluator.close()
    return dict(label=label, mode=mode, variant=variant, rows=rows, interrupts=interrupts)


def gate(run=False):
    old, build = compile_all()
    code = {name: sha((HERE/name).read_bytes()) for name in ('gate.py','native.py')}
    plan = dict(old=old, build=build, code=code)
    paths = {}
    def stage(key, compute):
        path = OUT/'gate'/(key+'.json.gz')
        result = cached(path, sha(dump([plan, key])), compute if run else None)
        paths[key] = sha(path.read_bytes())
        return result

    def walks():
        with mp.get_context('spawn').Pool(2) as pool:
            return pool.map(trace_gate, [(plan, label) for label in LABELS])

    traces = stage('traces', walks)
    require([x['label'] for x in traces] == list(LABELS), 'walk results')
    if run:
        print('Traces', traces[0]['counts'], flush=True)
    for label in LABELS:
        tasks = [(plan,label,m,v,i) for i in range(4) for m in PATHS for v in ('check','speed')]
        def probe():
            with mp.get_context('spawn').Pool(8) as pool:
                return pool.map(search_gate, tasks, chunksize=1)
        data = stage(label, probe)
        require(len(data) == len(tasks), 'gate count')
        for d, t in zip(data, tasks):
            require((d['label'],d['mode'],d['variant']) == t[1:4] and
                    [r['index'] for r in d['rows']] == list(range(t[4],156,4)) and
                    len(d['interrupts']) == (3 if t[4] == 0 else 0), 'search coverage')
        for m in PATHS[1:]:
            for offset in range(4):
                a,b = [x['rows'] for x in data if x['mode'] == m and x['rows'][0]['index'] == offset]
                require([r['stats'] for r in a] == [r['stats'] for r in b], 'cache mismatch')
        if run:
            print(label, '156 roots x 6 builds passed', flush=True)
    receipt = dict(plan=sha(dump(plan)), results=paths)
    if run:
        seal(OUT/'gate.json', receipt)
    require(read(OUT/'gate.json') == receipt, 'gate not sealed')
    return plan, sha(dump(receipt))


if __name__ == '__main__':
    gate(True)

