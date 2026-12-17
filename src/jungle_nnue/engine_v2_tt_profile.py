"""V2-3A: bounded TT profiling of frozen V2-1, with saved-tree verification."""
from contextlib import ExitStack
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from . import playground_simd as assets
from .engine.native_simd import NativeSimdSearcher, audit_simd_native
from .engine.profiles import VECTOR, digest
from .engine.rules import Position
from .engine_v2_profile import ROOT, CASES

OUT = ROOT / 'artifacts/runs/engine-search/v2-tt-profile-v1'
VECTOR_MANIFEST = ROOT / 'artifacts/runs/engine-search/v2-vector-v1/manifest.json'
INDICES = (0, 9, 32, 41, 64, 73, 96, 105)
BUDGETS = (0, 100, 350, 1000)
KEYS = ('hash_calls', 'hash_ns', 'key_calls', 'key_ns', 'probe_calls', 'probe_ns',
        'store_calls', 'store_ns', 'hint_calls', 'hint_ns', 'key_bytes')
LIMIT_SECONDS = 180


class Stats(ct.Structure):
    _fields_ = [(key, ct.c_int64) for key in KEYS]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def ref(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=assets.digest(path.read_bytes()))


def comparable(result):
    result = json.loads(json.dumps(result, allow_nan=False))
    result.pop('seconds')
    for iteration in result['iterations']:
        iteration.pop('seconds')
        iteration.pop('cumulative_seconds')
    if result['stop_reason'] == 'time_budget':
        result['stop_reason'] = 'node_budget'
    return json.dumps(result, sort_keys=True, allow_nan=False)


def limits(ms):
    return (dict(max_depth=64, max_nodes=2000000, time_limit=ms/1000) if ms
            else dict(max_depth=4, max_nodes=2000000))


def check(row):
    a, b = row['baseline'], row['shadow']
    if comparable(a['result']) != comparable(b['result']):
        raise ValueError('TT instrumentation changed a non-time result')
    stats = b['tt_profile']
    if (set(stats) != set(KEYS) or min(stats.values()) < 0 or stats['key_bytes'] <= 0
            or stats['probe_calls'] != b['result']['tt_probes']):
        raise ValueError('invalid TT profile accounting')
    regions = sum(stats[k+'_ns'] for k in ('probe', 'store', 'hint'))
    if regions > b['result']['seconds']*1e9:
        raise ValueError('TT regions exceed the profiled search time')


def summarize(rows):
    out = {}
    for name in ('H0', 'M1'):
        out[name] = {}
        for ms in BUDGETS:
            group = [r for r in rows if r['model'] == name and r['ms'] == ms]
            total = {k: sum(r['shadow']['tt_profile'][k] for r in group)
                     for k in KEYS if k != 'key_bytes'}
            original = sum(r['baseline']['elapsed'] for r in group)
            shadow = sum(r['shadow']['elapsed'] for r in group)
            inside = sum(r['shadow']['result']['seconds'] for r in group)
            regions = sum(total[k+'_ns'] for k in ('probe', 'store', 'hint'))
            out[name][str(ms)] = dict(count=len(group), totals=total,
                key_bytes=group[0]['shadow']['tt_profile']['key_bytes'],
                baseline_seconds=original, shadow_seconds=shadow,
                shadow_to_baseline=shadow/original,
                tt_region_pct=100*regions/(inside*1e9),
                tt_parts_pct={k:100*total[k+'_ns']/regions for k in ('probe','store','hint')},
                nested_hash_key_pct={k:100*total[k+'_ns']/regions for k in ('hash','key')},
                baseline_nps=sum(r['baseline']['result']['nodes'] for r in group)/original)
    return out


def build_shadow(manifest):
    build = manifest['builds']['both']
    paths = dict(build['sources'])
    header = 'engine/native/search_tt_profile_f64.h'
    raw = subprocess.check_output(['git', 'show', manifest['revision']+':'+header], cwd=ROOT)
    paths[header] = assets.digest(raw)
    for path, sha in paths.items():
        raw = subprocess.check_output(['git', 'show', manifest['revision']+':'+path], cwd=ROOT)
        if assets.digest(raw) != sha:
            raise ValueError('frozen V2-1 source changed: '+path)
        target = OUT/'source'/path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    library = OUT/'libjungle_tt_profile_v21_f64.so'
    flags = [*build['flags'], '-DJUNGLE_TT_PROFILE']
    subprocess.run(['c++', *flags,
                    str(OUT/'source/engine/native/terra_simd_acc_f64.cpp'),
                    str(OUT/'source/engine/native/search_simd_direct_den_acc_f64.cpp'),
                    '-o', str(library)], check=True, capture_output=True, timeout=60)
    return library, dict(flags=flags, source_revision=manifest['revision'],
                         sources=[ref(OUT/'source'/p) for p in paths], library=ref(library))


def start():
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT):
        raise ValueError('freeze the TT profiling code first')
    protocol = assets.frozen_binding(ROOT, VECTOR, 'H0')
    assets.frozen_binding(ROOT, VECTOR, 'M1')
    manifest = assets.read(VECTOR_MANIFEST)
    if (manifest['protocol'] != assets.PROTOCOL_SHA256
            or manifest['cases'] != assets.digest(CASES.read_bytes())
            or manifest['builds']['both']['library_sha256'] != protocol['library']['sha256']):
        raise ValueError('frozen V2-1 manifest mismatch')
    os.sched_setaffinity(0, {22})
    OUT.mkdir(parents=True, exist_ok=False)
    begin = perf_counter()
    library, build = build_shadow(manifest)
    revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    experiment = dict(revision=revision, cpu=22, seconds=LIMIT_SECONDS, indices=INDICES,
        budgets=BUDGETS, vector_manifest=ref(VECTOR_MANIFEST), cases=ref(CASES),
        protocol=ref(ROOT/assets.PROTOCOL_PATH), baseline_library=protocol['library'],
        models=protocol['models'], build=build,
        source=ref(Path(__file__)),
        interpretation='One pass per model/root/budget; nested timers perturb execution. No speedup or match claim.')
    write(OUT/'protocol.json', experiment)
    identity = assets.digest((OUT/'protocol.json').read_bytes())
    cases = assets.read(CASES)['roots']
    rows = []
    with ExitStack() as stack:
        engines = {}
        for name in ('H0', 'M1'):
            engines[name] = {}
            for arm in ('baseline','shadow'):
                config = (protocol if arm == 'baseline' else
                          dict(protocol, library=dict(path=str(library), sha256=build['library']['sha256'])))
                model = assets.evaluator(ROOT, config, name)
                stack.callback(model.close)
                searcher = NativeSimdSearcher(model)
                if searcher.identity != assets.expected_identity(config, 'avx2', name):
                    raise ValueError('TT profiling engine identity mismatch')
                engines[name][arm] = searcher
            lib = engines[name]['shadow'].evaluator.lib
            lib.jungle_search_tt_profile_abi.restype = ct.c_char_p
            lib.jungle_search_tt_profile_size.restype = ct.c_size_t
            if (lib.jungle_search_tt_profile_abi() != b'jungle-tt-profile-ns-v1'
                    or lib.jungle_search_tt_profile_size() != ct.sizeof(Stats)):
                raise ValueError('TT profile ABI mismatch')
            lib.jungle_search_tt_profile_last.argtypes = [ct.POINTER(Stats)]
            lib.jungle_search_tt_profile_last.restype = ct.c_int
            engines[name]['baseline'].search(Position.from_dict(cases[0]['position']), max_depth=3)
            engines[name]['shadow'].search(Position.from_dict(cases[0]['position']), max_depth=3)
        for j, index in enumerate(INDICES):
            p = Position.from_dict(cases[index]['position'])
            for ms in BUDGETS[j%4:]+BUDGETS[:j%4]:
                for name in ('H0','M1')[::(-1 if (j+ms)%2 else 1)]:
                    if perf_counter()-begin > LIMIT_SECONDS-5:
                        raise TimeoutError('TT profiling budget exceeded; saved pairs retained')
                    pair = dict(model=name, index=index, group=cases[index]['group'], ms=ms)
                    baseline = engines[name]['baseline']
                    start_time = perf_counter()
                    r = baseline.search(p, **limits(ms)).to_dict()
                    pair['baseline'] = dict(result=r, elapsed=perf_counter()-start_time, native_identity=baseline.identity)
                    if not r['completed_depth'] or (not ms and r['completed_depth'] != 4
                            and r['stop_reason'] not in ('proven_win','proven_loss')):
                        raise ValueError('incomplete baseline search')
                    replay_limits = (dict(max_depth=64, max_nodes=r['nodes'])
                                     if r['stop_reason'] == 'time_budget' else limits(ms))
                    shadow = engines[name]['shadow']
                    start_time = perf_counter()
                    other = shadow.search(p, **replay_limits).to_dict()
                    elapsed = perf_counter()-start_time
                    stats = Stats()
                    if shadow.evaluator.lib.jungle_search_tt_profile_last(ct.byref(stats)):
                        raise ValueError('missing TT profile')
                    pair['shadow'] = dict(result=other, elapsed=elapsed, native_identity=shadow.identity,
                                          limits=replay_limits, tt_profile={k:getattr(stats,k) for k in KEYS})
                    check(pair)
                    source = protocol['models'][name]['source']
                    portable = assets.portable_model(str(ROOT), source['path'], source['sha256'])
                    audit_simd_native(p.to_dict(), pair['baseline'], limits(ms), portable,
                                      baseline.identity, 512-len(protocol['unsafe_columns'][name]))
                    pair['check'] = digest(pair)
                    write(OUT/f'pair-{len(rows):03}.json', dict(identity=identity, **pair))
                    rows.append(pair)
            print('TT profile', index, len(rows), 'pairs', flush=True)
    write(OUT/'summary.json', dict(protocol_sha256=identity, revision=revision, count=len(rows),
        used_seconds=perf_counter()-begin, statistics=summarize(rows),
        interpretation=experiment['interpretation']))


def verify():
    experiment = assets.read(OUT/'protocol.json')
    identity = assets.digest((OUT/'protocol.json').read_bytes())
    refs = [experiment[k] for k in ('vector_manifest','cases','protocol','baseline_library','source')]
    refs += experiment['build']['sources'] + [experiment['build']['library']]
    refs += [model[k] for model in experiment['models'].values() for k in ('source','artifact')]
    for item in refs:
        if assets.digest((ROOT/item['path']).read_bytes()) != item['sha256']:
            raise ValueError('TT evidence changed: '+item['path'])
    cases = assets.read(CASES)['roots']
    protocol = assets.read(ROOT/assets.PROTOCOL_PATH)
    protocol['library'] = experiment['baseline_library']
    rows = []
    for path in sorted(OUT.glob('pair-*.json')):
        row = assets.read(path)
        if row.pop('identity') != identity:
            raise ValueError('TT pair protocol mismatch')
        checksum = row.pop('check')
        if digest(row) != checksum:
            raise ValueError('TT pair checksum mismatch')
        check(row)
        name = row['model']
        for arm in ('baseline','shadow'):
            config = (protocol if arm=='baseline' else
                      dict(protocol, library=experiment['build']['library']))
            if row[arm]['native_identity'] != assets.expected_identity(config, 'avx2', name):
                raise ValueError('saved TT identity mismatch')
        source = experiment['models'][name]['source']
        portable = assets.portable_model(str(ROOT), source['path'], source['sha256'])
        audit_simd_native(cases[row['index']]['position'], row['baseline'], limits(row['ms']),
                          portable, row['baseline']['native_identity'],
                          512-len(protocol['unsafe_columns'][name]))
        rows.append(row)
    expected = {(n,i,ms) for n in ('H0','M1') for i in INDICES for ms in BUDGETS}
    if len(rows) != len(expected) or {(r['model'],r['index'],r['ms']) for r in rows} != expected:
        raise ValueError('incomplete TT profiling schedule')
    summary = assets.read(OUT/'summary.json')
    if (summary['protocol_sha256'] != identity or summary['statistics'] != summarize(rows)
            or summary['count'] != len(rows) or summary['used_seconds'] > LIMIT_SECONDS):
        raise ValueError('TT summary mismatch or budget exceeded')
    print('verified V2-3A:',len(rows),'pairs;',2*len(rows),'searches')
    return summary


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv)>1 else 'start'
    if command == 'start':
        start()
    elif command == 'verify':
        verify()
    elif command == 'export':
        summary = verify()
        summary['evidence'] = [ref(OUT/'protocol.json'), ref(OUT/'summary.json')]
        write(ROOT/'docs/experiments/engine-search-v1/v2-tt-profile-summary.json',summary)
    else:
        raise SystemExit('start | verify | export')
