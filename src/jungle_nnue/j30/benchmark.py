"""J30 paired, fixed-node validation on historical C30 families."""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time

from jungle_nnue.engine.experimental_paths import build_probe, open_search
from jungle_nnue.engine.rules import Move, Position, initial_position, play, adjudicate

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / 'artifacts/runs/rl-j28/20261221-v1'
NIGHT = ROOT / 'artifacts/runs/rl-j30-night/20261222-v1'
LABELS = ['G1-2521', 'G1-2522', 'H0', 'E-2521', 'E-2522',
          'B6-2521', 'B6-2522', 'R-2521', 'R-2522']
BUDGETS = (8192, 21194)
WIDTHS = (1, 12, 8)
N = 144


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    data = file.read_bytes()
    return json.loads(gzip.decompress(data) if file.suffix == '.gz' else data)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(file, obj):
    raw = json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()
    part = file.with_suffix('.part')
    part.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0) if file.suffix == '.gz' else raw)
    part.replace(file)


def ref_game(folder, key, sha):
    p = folder / (key + '.json.gz')
    raw = p.read_bytes()
    require(digest(raw) == sha, key)
    g = json.loads(gzip.decompress(raw))
    require(g['key'] == key and g['prefix'] == g['moves'][:16], key)
    return g


def roots():
    # Exactly one sample per independent family. Never filter by winner or score.
    records = [json.loads(s) for s in (OLD/'review/external.jsonl').read_text().splitlines()]
    games = sorted((r for r in records if r['pair'] == 'H0-Misty' and r['side'] == 1),
                   key=lambda r: r['family'])
    random.Random(302312).shuffle(games)
    prior = {json.loads(s)['family'] for s in (NIGHT/'review/matches/external.jsonl').read_text().splitlines()}
    result = []
    used = set()
    for row in games:
        require(row['family'] not in prior, 'J30 overlap')
        g = ref_game(OLD/'raw/external', row['key'], row['sha'])
        band = len(result) % 3
        t = (18, 60, 120)[band] + 2 * ((len(result)//3) % 8)
        if len(g['moves']) <= t+3:
            continue
        p = initial_position()
        for m in g['moves'][:t]:
            p = play(p, Move(*m))
        if (p.board, p.side) in used:
            continue
        used.add((p.board, p.side))
        result.append(dict(index=len(result), family=row['family'], key=row['key'], sha=row['sha'],
                           pos=p.to_dict(), band=band, moves=g['moves'][:t+3]))
        if len(result) == N:
            break
    require(len(result) == len({r['family'] for r in result}) == N, 'coverage')
    random.Random(312313).shuffle(result)
    return result


def cores():
    selected = {}
    for i in sorted(os.sched_getaffinity(0)):
        sib = Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text()
        selected.setdefault(sib, i)
    return list(selected.values())


def configure(out):
    out.mkdir(parents=True, exist_ok=True)
    builds = out/'builds.json'
    if not builds.exists():
        save(builds, {m: build_probe(ROOT, out, m) for m in 'AB'})
    libraries = read(builds)
    for m, lib in libraries.items():
        require(lib['mode'] == m and digest((ROOT/lib['path']).read_bytes()) == lib['sha256'], m)
        require(lib['overlay'] == digest((ROOT/'engine/experimental/j30-paths.patch').read_bytes()), 'overlay')
        for f, sha in lib['sources'].items():
            require(sha == digest((ROOT/f).read_bytes()), f)
    spec = read(NIGHT/'models.json')
    cfg = read(OLD/'protocol.json')
    for k, r in cfg['sources'].items():
        spec['models']['G1-'+k] = r['G1']
    spec['models'] = {k:spec['models'][k] for k in LABELS}
    cpus = cores()
    require(len(cpus) >= max(WIDTHS), 'need 12 physical cores')
    s = dict(models=spec, libs=libraries, cpus=cpus, roots=roots(), budgets=list(BUDGETS),
             widths=list(WIDTHS), misty=cfg['misty'], kernel=platform.release(), python=sys.version,
             compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
             cpu=next(l.strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in l),
             code={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in
                   (Path(__file__), ROOT/'src/jungle_nnue/engine/experimental_paths.py')})
    file = out/'plan.json'
    if file.exists():
        require(read(file) == s, 'frozen plan differs')
    else:
        save(file, s)
    return s


def signature(d):
    # Keep every non-timing search field. Only path-dependent work counts differ.
    clean = {k:v for k,v in d.items() if k not in ('seconds','cache_stats','iterations')}
    clean['iterations'] = [{k:v for k,v in i.items() if k not in ('seconds','cumulative_seconds')}
                           for i in d['iterations']]
    common = ('pushes','pops','state_copy_bytes','peak_frames','safe_columns','unsafe_columns','restored')
    clean['cache_stats'] = {k:d['cache_stats'][k] for k in common}
    return digest(json.dumps(clean, sort_keys=True, allow_nan=False).encode())


def engine(plan, label, mode):
    eng = open_search(ROOT, plan['models'], label, path=mode,
                      probe=plan['libs'][mode] if mode == 'B' else None)
    require(eng.identity['simd_backend'] == 'avx2', 'expected AVX2')
    return eng


def initialize(plan, barrier):
    global PLAN, BARRIER, ENGINES
    PLAN, BARRIER, ENGINES = plan, barrier, {}


def measure(task):
    lane, width, label, mode, budget, indices = task
    os.sched_setaffinity(0, {PLAN['cpus'][lane]})
    if (label,mode) not in ENGINES:
        if len(ENGINES) >= 2:
            for e in ENGINES.values():
                e.evaluator.close()
            ENGINES.clear()
        ENGINES[label,mode] = engine(PLAN, label, mode)
    e = ENGINES[label,mode]
    samples = [(r['index'], Position.from_dict(r['pos'])) for r in PLAN['roots']]
    batch = [samples[i] for i in indices[lane::width]]
    e.search(batch[0][1], max_nodes=2048)
    BARRIER.wait(90)
    start = time.perf_counter()
    raw = [(i, e.search(p, max_nodes=budget).to_dict()) for i,p in batch]
    end = time.perf_counter()
    rows = []
    for i,d in raw:
        c = d['cache_stats']
        require(d['root_restored'] and c['restored'] and d['completed_depth'] > 0, 'incomplete search')
        require(mode == 'A' or (c['delta_views']==0 and c['copy_bytes']==0), 'unexpected B delta')
        rows.append(dict(index=i, signature=signature(d), record=d))
    return dict(start=start, end=end, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                rows=rows, lane=lane)


def timing(out, plan):
    ctx = mp.get_context('spawn')
    for w in WIDTHS:
        with ctx.Pool(w, initializer=initialize, initargs=(plan, ctx.Barrier(w))) as pool:
            for li,label in enumerate(LABELS):
                for bi,budget in enumerate(BUDGETS):
                    stem = f'{label}-{budget}'
                    file = out/f'w{w}-{stem}.json.gz'
                    if file.exists():
                        doc = read(file)
                    else:
                        doc = dict(label=label, budget=budget, width=w, rounds=[])
                        for half in range(2):
                            ids = list(range(half*N//2, (half+1)*N//2))
                            for mode in ('AB' if (li+bi+half)%2 == 0 else 'BA'):
                                args = [(i,w,label,mode,budget,ids) for i in range(w)]
                                lanes = pool.map(measure, args, chunksize=1)
                                doc['rounds'].append(dict(path=mode, lanes=lanes))
                        save(file, doc)
                    require(doc['label']==label and doc['width']==w and doc['budget']==budget, stem)
                    sig = signatures(doc)
                    if w != 1:
                        require(sig == signatures(read(out/f'w1-{stem}.json.gz')), 'parallel mismatch '+stem)
                    print(time.strftime('%T'), w, stem, 'OK', flush=True)


def signatures(doc):
    paths = {m:{} for m in 'AB'}
    for r in doc['rounds']:
        for lane in r['lanes']:
            for x in lane['rows']:
                i = x['index']
                s = paths[r['path']]
                require(i not in s and signature(x['record']) == x['signature'], 'duplicate or damaged signature')
                s[i] = x['signature']
    require(set(paths['A']) == set(range(N)) and paths['A'] == paths['B'], 'A/B result differs')
    return paths['A']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    plan = configure(out)
    print('Frozen',len(plan['roots']),'roots',flush=True)
    timing(out, plan)


if __name__ == '__main__':
    main()
