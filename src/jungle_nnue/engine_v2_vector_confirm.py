"""Direct V2-1 confirmation against frozen SIMD v2 on V2-0 non-proof roots."""
from contextlib import ExitStack
import json
import os
import subprocess
from time import perf_counter

from .engine_v2_vector import OUT, ROOT, CASES, assets, native_simd, Position, tree
from .engine.profiles import SearchProfile

ROOTS = (0, 9, 27, 32, 41, 64, 73, 96, 105)


def main():
    os.sched_setaffinity(0, {22})
    protocol = assets.frozen_binding(ROOT)
    manifest = assets.read(OUT/'manifest.json')
    lib = OUT/'both/libjungle_simd_direct_den_history_acc_f64.so'
    sha = assets.digest(lib.read_bytes())
    if (sha != manifest['builds']['both']['library_sha256'] or
            manifest['cases'] != assets.digest(CASES.read_bytes()) or
            manifest['protocol'] != assets.PROTOCOL_SHA256):
        raise ValueError('asset mismatch')
    if subprocess.check_output(['git','status','--porcelain'], cwd=ROOT):
        raise ValueError('freeze first')
    cases = assets.read(CASES)['roots']
    rows = []
    limits = SearchProfile('eval', time_ms=350).limits
    for name in ('M1','H0'):
        with ExitStack() as stack:
            engines = {}
            for k in ('frozen','both'):
                config = protocol if k=='frozen' else dict(protocol, library=dict(path=str(lib)))
                model = assets.evaluator(ROOT, config, name)
                stack.callback(model.close)
                engines[k] = native_simd.NativeSimdSearcher(model)
                identity = assets.expected_identity(protocol,'avx2',name)
                if k=='both':
                    identity['library_sha256'] = sha
                if engines[k].identity != identity:
                    raise ValueError('unexpected backend')
            for j,i in enumerate(ROOTS):
                pos = Position.from_dict(cases[i]['position'])
                order = ('frozen','both') if j%2 else ('both','frozen')
                fixed = [tree(engines[k].search(pos, max_nodes=65536)) for k in order]
                if fixed[0] != fixed[1]:
                    raise ValueError('65536 search mismatch')
                for k in order + order[::-1]:
                    start = perf_counter()
                    r = engines[k].search(pos, **limits).to_dict()
                    elapsed = perf_counter()-start
                    rows.append(dict(model=name, index=i, arm=k, result=r, elapsed=elapsed,
                                     native_identity=engines[k].identity))
    for row in rows:
        name = row['model']
        ref = protocol['models'][name]['source']
        portable = assets.portable_model(str(ROOT), ref['path'], ref['sha256'])
        native_simd.audit_simd_native(cases[row['index']]['position'], row, limits, portable,
                                      row['native_identity'], 512-len(protocol['unsafe_columns'][name]))
    with (OUT/'confirm.json').open('x') as f:
        json.dump(dict(revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,
                  text=True).strip(), rows=rows), f)


if __name__ == '__main__':
    main()
