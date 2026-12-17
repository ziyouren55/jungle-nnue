"""V2-0: time the frozen library, then replay identical trees in a temporary build."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter

from . import playground_simd as assets
from .engine import native_simd
from .engine.benchmark import signature
from .engine.profiles import SearchProfile
from .engine.rules import Position

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json'
BASE = ROOT / 'artifacts/runs/engine-search/v2-profile-v1'
INDICES = (0,9,18,27,32,41,50,59,64,73,78,91,96,105,102,123)
PARTS = ('features', 'refresh', 'network', 'affine', 'moves', 'den', 'probe', 'store', 'order')
HEADER = """
#pragma once
#include <chrono>
namespace profile_v2 {
using Clock = std::chrono::steady_clock;
inline thread_local long long totals[9]{};
struct Scope;
inline thread_local Scope* active=nullptr;
struct Scope {
    int slot;
    Scope* parent=active;
    long long children=0;
    Clock::time_point start=Clock::now();
    explicit Scope(int i):slot(i) { active=this; }
    ~Scope() {
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        totals[slot]+=ns-children;
        active=parent;
        if(parent) parent->children+=ns;
    }
};
}
"""
EXPORT = """
extern "C" void profile_read(long long* dst) {
    for(int i=0;i<9;++i) { dst[i]=profile_v2::totals[i]; profile_v2::totals[i]=0; }
}
"""


def instrument(tmp, protocol):
    folder = tmp/'engine/native'
    folder.mkdir(parents=True)
    (folder/'profile.h').write_text(HEADER)
    hooks = {
        'terra_f64.cpp': [('std::vector<int> features(', 'features'),
                          ('void affine_layer(', 'affine'), ('void evaluate(const Model&', 'network')],
        'terra_acc_f64.cpp': [('void ensure(size_t depth)', 'refresh'),
                              ('void evaluate(double* out,Trace* trace)', 'network')],
        'search_f64.cpp': [('std::vector<Move> moves(', 'moves'), ('bool immediate_den(', 'den'),
                           ('void save(int depth,', 'store'), ('void order(std::vector', 'order'),
                           ('if (capacity) {\n#ifdef JUNGLE_TT_PROFILE', 'probe')]}
    for path, sha in protocol['build']['sources'].items():
        raw = subprocess.check_output(['git', 'show', protocol['revision']+':'+path], cwd=ROOT)
        if assets.digest(raw) != sha:
            raise ValueError('source drift: '+path)
        code = raw.decode()
        name = Path(path).name
        for anchor, part in hooks.get(name, []):
            if code.count(anchor) != 1:
                raise ValueError('ambiguous timer: '+anchor)
            i = code.index('{', code.index(anchor)) + 1
            code = code[:i] + f' profile_v2::Scope timer_{part}({PARTS.index(part)});' + code[i:]
        if name in hooks:
            code = '#include "profile.h"\n' + code
        if name == 'search_f64.cpp':
            code += EXPORT
        (tmp/path).write_text(code)
    try:
        return native_simd.build(tmp, tmp/'build')
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.decode()) from exc


def counters(model):
    data = (ct.c_longlong * len(PARTS))()
    model.lib.profile_read.restype = None
    model.lib.profile_read(data)
    return {k: v/1e9 for k, v in zip(PARTS, data)}


def infer(model, p, repeats):
    start = perf_counter()
    for _ in range(repeats):
        out = model.probabilities(p)
    return out, perf_counter()-start


def compare(result, replay):
    a, b = signature(result), signature(replay)
    if a['stop_reason'] == 'time_budget':
        a['stop_reason'] = 'node_budget'
    if a != b or result['cache_stats'] != replay['cache_stats']:
        raise ValueError('instrumented tree differs')


def measure(original, shadow, p, ms):
    limits = SearchProfile('eval', time_ms=ms).limits if ms else dict(max_depth=4)
    start = perf_counter()
    r = original.search(p, **limits).to_dict()
    wall = perf_counter()-start
    if not r['completed_depth'] or (not ms and r['completed_depth'] != 4 and
                                    r['stop_reason'] not in ('proven_win', 'proven_loss')):
        raise ValueError('incomplete search')
    if r['stop_reason'] == 'time_budget':
        limits = dict(max_nodes=r['nodes'])
    counters(shadow.evaluator)
    start = perf_counter()
    other = shadow.search(p, **limits).to_dict()
    cost = perf_counter()-start
    parts = counters(shadow.evaluator)
    compare(r, other)
    if min(parts.values()) < 0 or sum(parts.values()) > cost:
        raise ValueError('invalid timer nesting')
    return dict(ms=ms, wall=wall, shadow=cost, parts=parts, result=r, checked=signature(other))


def summary(rows):
    out = {}
    for name in ('H0', 'M1'):
        batch = [r for r in rows if r['model']==name]
        if not batch:
            continue
        out[name] = dict(infer_us=median(r['infer'] for r in batch)*1e6,
                         infer_pct={k:100*sum(r['infer_parts'][k] for r in batch) /
                                    sum(r['infer_shadow'] for r in batch) for k in PARTS})
        for ms in (0,100,350,1000):
            group = [g for row in batch for g in row['runs'] if g['ms']==ms]
            results = [g['result'] for g in group]
            wall = sum(g['wall'] for g in group)
            shadow = sum(g['shadow'] for g in group)
            parts = {key:100*sum(g['parts'][key] for g in group)/shadow for key in PARTS}
            nodes = sum(r['nodes'] for r in results)
            out[name][str(ms)] = dict(count=len(group),
                timed_out=sum(r['stop_reason']=='time_budget' for r in results), nps=nodes/wall,
                median_ms=median(g['wall'] for g in group)*1000,
                max_ms=max(g['wall'] for g in group)*1000,
                depth=median(r['completed_depth'] for r in results),
                unfinished_pct=100*sum(r['nodes']-r['iterations'][-1]['cumulative_nodes'] for r in results)/nodes,
                outside_pct=100*(1-sum(r['seconds'] for r in results)/wall),
                shadow_ratio=shadow/wall, parts_pct=parts, residual_pct=100-sum(parts.values()),
                tt_hit_pct=100*sum(r['tt_hits'] for r in results)/nodes,
                tt_cut_pct=100*sum(r['tt_cutoffs'] for r in results)/nodes)
    return out


def run(smoke):
    os.sched_setaffinity(0, {22})
    protocol = assets.frozen_binding(ROOT)
    roots = assets.read(CASES)['roots']
    revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        lib, build = instrument(Path(folder), protocol)
        manifest = dict(revision=revision, build=build, cpu=22, cases=assets.digest(CASES.read_bytes()),
                        protocol=assets.PROTOCOL_SHA256, models=protocol['models'])
        if not smoke:
            if subprocess.check_output(['git','status','--porcelain'], cwd=ROOT):
                raise ValueError('freeze the profiling code first')
            BASE.mkdir(parents=True, exist_ok=False)
            (BASE/'manifest.json').write_text(json.dumps(manifest, indent=2))
        for name in ('H0', 'M1'):
            original = assets.evaluator(ROOT, protocol, name)
            shadow = assets.evaluator(ROOT, dict(protocol, library=dict(path=str(lib))), name)
            try:
                a, b = map(native_simd.NativeSimdSearcher, (original, shadow))
                if a.identity != assets.expected_identity(protocol, 'avx2', name) or b.identity != dict(
                        a.identity, library_sha256=build['library_sha256']):
                    raise ValueError('backend drift')
                for j, i in enumerate(INDICES[:1] if smoke else INDICES):
                    p = Position.from_dict(roots[i]['position'])
                    if i == 0:
                        for engine in (a,b):
                            engine.search(p, max_depth=3)
                    counters(shadow)
                    value, elapsed = infer(original, p, 512)
                    check, cost = infer(shadow, p, 512)
                    if value != check:
                        raise ValueError('full inference differs')
                    row = dict(model=name, index=i, group=roots[i]['group'], infer=elapsed/512, infer_shadow=cost/512,
                               infer_parts={k:v/512 for k,v in counters(shadow).items()}, runs=[])
                    budgets = [0,100,350,1000]
                    shift = (j+j//4)%4
                    for ms in budgets[shift:]+budgets[:shift]:
                        row['runs'].append(measure(a,b,p,ms))
                    rows.append(row)
                    print(name, i, [r['result']['nodes'] for r in row['runs']], flush=True)
                    if not smoke:
                        (BASE/f'{name}-{i}.json').write_text(json.dumps(row))
            finally:
                original.close()
                shadow.close()
    if not smoke:
        (BASE/'summary.json').write_text(json.dumps(summary(rows), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args().smoke)
