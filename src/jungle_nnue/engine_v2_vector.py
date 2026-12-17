"""V2-1 exact Float64 factorial screen. No replacement of frozen assets."""
from contextlib import ExitStack
import json
import os
from statistics import median
import subprocess
from time import perf_counter

from .engine.native_accumulator import NativeAccumulator
from .engine.rules import legal_moves, play
from .engine_v2_profile import ROOT, CASES, INDICES, assets, native_simd, Position

OUT = ROOT/'artifacts/runs/engine-search/v2-vector-v1'
ARMS = ('base', 'front', 'block', 'both')
BUDGETS = (768, 3072, 8192)


def exact(obj):
    # JSON preserves signed zeros and round-trips finite binary64 values.
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def tree(result):
    data = result.to_dict()
    del data['seconds']
    for it in data['iterations']:
        del it['seconds'], it['cumulative_seconds']
    return exact(data)


def traces(model, p):
    acc = NativeAccumulator(model, p)
    try:
        result = [model.trace(p), acc.trace()]
        if legal_moves(p):
            acc.push(play(p, legal_moves(p)[0]))
            result.append(acc.trace())
            acc.pop()
        return exact(result)
    finally:
        acc.close()


def screen(name, models, roots):
    engines = {k:native_simd.NativeSimdSearcher(m) for k,m in models.items()}
    for m in engines.values():
        if m.identity['simd_backend'] != 'avx2':
            raise ValueError('AVX2 required')
    for i, p in enumerate(roots):
        expected = traces(models['frozen'], p)
        for k in ARMS:
            if traces(models[k], p) != expected:
                raise ValueError((name, i, k, 'trace mismatch'))
    rows = []
    for j, i in enumerate(INDICES):
        p = roots[i]
        for n in BUDGETS:
            expected = tree(engines['frozen'].search(p, max_nodes=n))
            for k in ARMS:
                if tree(engines[k].search(p, max_nodes=n)) != expected:
                    raise ValueError((name, i, n, k, 'warmup mismatch'))
            for rep in range(4):
                shift = (rep+j)%4
                times = {}
                for k in ARMS[shift:]+ARMS[:shift]:
                    start = perf_counter()
                    r = engines[k].search(p, max_nodes=n)
                    times[k] = perf_counter()-start
                    if tree(r) != expected:
                        raise ValueError((name, i, n, k, 'tree mismatch'))
                rows.append(dict(index=i, budget=n, nodes=r.nodes, times=times,
                                 signature=assets.digest(expected.encode())))
    return rows


def report(rows):
    out = {}
    for n in BUDGETS:
        group = [r for r in rows if r['budget']==n]
        total = {k:sum(r['times'][k] for r in group) for k in ARMS}
        nodes = sum(r['nodes'] for r in group)
        full = sorted({r['index'] for r in group if r['nodes']==n})
        out[n] = dict(nodes=nodes, seconds=total, nps={k:nodes/total[k] for k in ARMS},
                      speedup={k:total['base']/total[k] for k in ARMS}, full_roots=len(full),
                      median_full_speedup={k:median(
                          median(r['times']['base'] for r in group if r['index']==i) /
                          median(r['times'][k] for r in group if r['index']==i)
                          for i in full) for k in ARMS})
    return out


def main():
    os.sched_setaffinity(0, {22})
    if subprocess.check_output(['git','status','--porcelain'], cwd=ROOT):
        raise ValueError('freeze changes first')
    protocol = assets.frozen_binding(ROOT)
    roots = [Position.from_dict(row['position']) for row in assets.read(CASES)['roots']]
    OUT.mkdir(exist_ok=False)
    builds = {k:native_simd.build(ROOT, OUT/k, front=k in ('front','both'), block=k in ('block','both'))
              for k in ARMS}
    meta = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                cpu=22, protocol=assets.PROTOCOL_SHA256, cases=assets.digest(CASES.read_bytes()),
                builds={k:v[1] for k,v in builds.items()}, indices=INDICES, trace_roots=len(roots))
    (OUT/'manifest.json').write_text(json.dumps(meta, indent=2))
    results = {}
    for name in ('H0','M1'):
        with ExitStack() as stack:
            models = {}
            for k in ('frozen', *ARMS):
                conf = protocol if k=='frozen' else dict(protocol, library=dict(path=str(builds[k][0])))
                models[k] = assets.evaluator(ROOT, conf, name)
                stack.callback(models[k].close)
            rows = screen(name, models, roots)
            (OUT/f'{name}.json').write_text(json.dumps(rows))
            results[name] = report(rows)
            print(name, results[name][8192]['speedup'], flush=True)
    (OUT/'summary.json').write_text(json.dumps(dict(revision=meta['revision'], protocol=meta['protocol'],
        cases=meta['cases'], libraries={k:v['library_sha256'] for k,v in meta['builds'].items()},
        results=results), indent=2))


if __name__ == '__main__':
    main()
