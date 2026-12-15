"""E2b scalar evaluation cost diagnosis using the frozen E2a model and roots."""
import ctypes as ct
import json
import math
from pathlib import Path
import os
from statistics import median
import subprocess
import sys
import time

from .c12_session import Session
from .engine.native_terra import FLAGS, NativeEvaluator, digest
from .engine.rules import Position

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/runs/engine-search/e2b-profile-v1'
ABI = 'jungle-terra-profile-f64-v1'
PHASES = ('full', 'features', 'front', 'tail')
SOURCES = ('engine/native/terra_f64.cpp', 'engine/native/terra_profile.cpp',
           'src/jungle_nnue/engine_native_profile.py', 'src/jungle_nnue/engine/native_terra.py',
           'docs/experiments/engine-search-v1/e2b-profile.md')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + chr(10))


def build():
    output = BASE / 'build'; output.mkdir(parents=True, exist_ok=True)
    library = output / 'libjungle_terra_profile.so'
    subprocess.run(['c++', *FLAGS, str(ROOT / 'engine/native/terra_profile.cpp'), '-o', str(library)],
                   capture_output=True, check=True, timeout=60)
    return library


def run():
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT).strip():
        raise ValueError('profile requires a clean worktree')
    BASE.mkdir(parents=True, exist_ok=True)
    if (BASE / 'summary.json').exists():
        print('profile complete; use verify'); return
    os.sched_setaffinity(0, {22})
    identity = digest(b''.join((ROOT / p).read_bytes() for p in SOURCES))
    with Session(BASE, identity, 180) as lease:
        library = build()
        parent_path = ROOT / 'artifacts/runs/engine-search/e2a-v1/protocol.json'
        parent = read(parent_path); model = parent['models']['M1']
        for p in ('engine/native/terra_f64.cpp',):
            expected = next(r['sha256'] for r in parent['code'] if r['path'] == p)
            if digest((ROOT / p).read_bytes()) != expected:
                raise ValueError('frozen evaluation source changed')
        artifact = ROOT / model['artifact']['path']
        evaluator = NativeEvaluator(artifact, library, model['source']['sha256'], model['artifact']['sha256'])
        lib = evaluator.lib; lib.jungle_terra_profile_abi.restype = ct.c_char_p
        if lib.jungle_terra_profile_abi().decode() != ABI:
            raise ValueError('profile ABI differs')
        lib.jungle_terra_profile.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.c_int, ct.c_int,
            ct.c_int64, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_int, ct.c_int,
            ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.c_char_p, ct.c_size_t]
        lib.jungle_terra_profile.restype = ct.c_int
        cases_path = ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json'
        manifest = dict(revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                        sources={p: digest((ROOT / p).read_bytes()) for p in SOURCES},
                        parent_sha256=digest(parent_path.read_bytes()), cases_sha256=digest(cases_path.read_bytes()),
                        library_sha256=digest(library.read_bytes()), flags=list(FLAGS), model=model,
                        compiler=subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
                        cpu=22, repeats=256, rounds=3)
        write(BASE / 'manifest.json', manifest)
        records = []
        for i, row in enumerate(read(cases_path)['roots']):
            if lease.remaining() < 10 or lease.stop.exists():
                lease.stop.touch(); return
            p = Position.from_dict(row['position']); expected = evaluator.probabilities(p)
            board = (ct.c_int * 63)(*p.board); times = []
            for rep in range(3):
                out, seconds, err = (ct.c_double * 3)(), (ct.c_double * 4)(), ct.create_string_buffer(256)
                if lib.jungle_terra_profile(evaluator.handle, board, 63, p.side, p.ply, p.no_capture,
                    p.rules.max_plies, p.rules.max_no_capture, 256, (i + rep) % 4, seconds, out, err, len(err)):
                    raise ValueError(err.value.decode())
                if tuple(out) != expected:
                    raise ValueError('profile decomposition changes probabilities')
                times.append(dict(zip(PHASES, seconds)))
            records.append(dict(root=i, seconds=times, probabilities=list(expected)))
            lease.pulse(stage='profile', roots=i+1)
        result = dict(roots=128, phase_us={phase: 1e6*median(median(r[phase] for r in row['seconds']) for row in records) for phase in PHASES},
                      max_probability_error=0, records=records)
        write(BASE / 'summary.json', result)
        manifest['summary_sha256'] = digest((BASE / 'summary.json').read_bytes())
        write(BASE / 'manifest.json', manifest)
        print(json.dumps({k:v for k,v in result.items() if k!='records'}, indent=2), flush=True)


def verify():
    manifest = read(BASE / 'manifest.json'); result = read(BASE / 'summary.json')
    for p, sha in manifest['sources'].items():
        if digest((ROOT / p).read_bytes()) != sha:
            raise ValueError('profile source changed')
    if digest((BASE / 'build/libjungle_terra_profile.so').read_bytes()) != manifest['library_sha256']:
        raise ValueError('profile library changed')
    if digest((BASE / 'summary.json').read_bytes()) != manifest['summary_sha256']:
        raise ValueError('profile result checksum differs')
    for path, key in ((ROOT / 'artifacts/runs/engine-search/e2a-v1/protocol.json', 'parent_sha256'),
                      (ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json', 'cases_sha256')):
        if digest(path.read_bytes()) != manifest[key]:
            raise ValueError('profile input changed')
    model = manifest['model']
    for ref in (model['source'], model['artifact']):
        if digest((ROOT / ref['path']).read_bytes()) != ref['sha256']:
            raise ValueError('profile model changed')
    for row in result['records']:
        if len(row['seconds']) != 3 or any(set(r) != set(PHASES) or any(not math.isfinite(v) or v <= 0 for v in r.values()) for r in row['seconds']):
            raise ValueError('invalid profile measurements')
    if result['roots'] != 128 or [r['root'] for r in result['records']] != list(range(128)):
        raise ValueError('profile coverage differs')
    phases = {phase: 1e6*median(median(r[phase] for r in row['seconds']) for row in result['records']) for phase in PHASES}
    if phases != result['phase_us'] or result['max_probability_error'] != 0:
        raise ValueError('profile summary differs')
    print('verified 128 profile roots; timings retained, no rerun')


if __name__ == '__main__':
    if sys.argv[1] == 'run': run()
    elif sys.argv[1] == 'verify': verify()
    else: raise SystemExit('run | verify')
