"""Independently audit saved V2-0 PVs and export a compact result."""
import json
from statistics import median

from .engine_v2_profile import BASE, CASES, ROOT, INDICES, assets, native_simd, signature, summary, SearchProfile


def verify():
    manifest = assets.read(BASE/'manifest.json')
    protocol = assets.frozen_binding(ROOT)
    if (manifest['cases'] != assets.digest(CASES.read_bytes()) or
            manifest['protocol'] != assets.PROTOCOL_SHA256 or manifest['models'] != protocol['models']):
        raise ValueError('profile inputs differ')
    cases = assets.read(CASES)['roots']
    rows = []
    timed = {}
    for name in ('H0', 'M1'):
        ref = protocol['models'][name]['source']
        portable = assets.portable_model(str(ROOT), ref['path'], ref['sha256'])
        identity = assets.expected_identity(protocol, 'avx2', name)
        for i in INDICES:
            row = assets.read(BASE/f'{name}-{i}.json')
            if (row['index'] != i or row['model'] != name or row['group'] != cases[i]['group']
                    or sorted(g['ms'] for g in row['runs']) != [0,100,350,1000]):
                raise ValueError('case mismatch')
            rows.append(row)
            for g in row['runs']:
                ms, r = g['ms'], g['result']
                limits = SearchProfile('eval', time_ms=ms).limits if ms else dict(max_depth=4)
                decision = dict(native_identity=identity, result=r, elapsed=g['wall'])
                native_simd.audit_simd_native(cases[i]['position'], decision, limits, portable,
                                              identity, 512-len(protocol['unsafe_columns'][name]))
                expected = signature(r)
                if r['stop_reason']=='time_budget':
                    expected['stop_reason']='node_budget'
                if expected != g['checked']:
                    raise ValueError('replay signature mismatch')
        timed[name] = {}
        for ms in (100,350,1000):
            games = [g for row in rows if row['model']==name for g in row['runs']
                     if g['ms']==ms and g['result']['stop_reason']=='time_budget']
            timed[name][ms] = dict(count=len(games),
                depth=median(g['result']['completed_depth'] for g in games),
                median_ms=1000*median(g['wall'] for g in games),
                max_ms=1000*max(g['wall'] for g in games),
                tail_pct=100*sum(g['result']['seconds']-g['result']['iterations'][-1]['cumulative_seconds']
                                 for g in games)/sum(g['result']['seconds'] for g in games))
    result = summary(rows)
    if result != assets.read(BASE/'summary.json'):
        raise ValueError('summary mismatch')
    return dict(revision=manifest['revision'], protocol=manifest['protocol'], cases=manifest['cases'],
                indices=INDICES, cpu=manifest['cpu'], compiler=manifest['build']['compiler'],
                model_sha256={k:protocol['models'][k]['source']['sha256'] for k in timed},
                all_roots=result, time_budget_only=timed)


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
