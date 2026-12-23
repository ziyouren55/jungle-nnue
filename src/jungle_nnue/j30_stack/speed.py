"""Historical 12-process paired blocks, pinned lanes and immutable receipts."""
from itertools import permutations
import multiprocessing as mp
import os
from pathlib import Path
import random
import resource
import shutil
import time

from jungle_nnue.engine.rules import Position
from jungle_nnue.j30.benchmark import cores
from jungle_nnue.j30_int.base import REF, atomic, dump, q16, read, require, seal, sha
from jungle_nnue.j30_int.gate import cached
from jungle_nnue.j30_int.speed import environment
from jungle_nnue.j30_int.verify import oracle_data
from .build import CAP, LABELS, PATHS, OUT
from .gate import gate
from .native import make

WIDTH = 12
REPS = 4
WARM = 2048


def schedule():
    jobs = []
    for rep in range(REPS):
        indices = list(range(144))
        random.Random(2360100+rep).shuffle(indices)
        for label in LABELS[::1 if rep%2 == 0 else -1]:
            orders = list(permutations(PATHS))
            random.Random(302360+rep+10*LABELS.index(label)).shuffle(orders)
            for block, order in enumerate(orders):
                jobs.append(dict(key=f'{label}-r{rep+1}-b{block+1}', label=label, rep=rep+1,
                                 block=block+1, order=list(order), indices=indices[24*block:24*block+24]))
    return jobs


def initialize(plan, barrier, lanes):
    global CPU, LANE, BARRIER, PLAN, ENGINES
    LANE, CPU = lanes.get(timeout=20)
    os.sched_setaffinity(0, {CPU})
    PLAN, BARRIER, ENGINES = plan, barrier, {}


def worker(arg):
    job, mode = arg
    require(os.sched_getaffinity(0) == {CPU}, 'affinity')
    label = job['label']
    if (label,mode) not in ENGINES:
        ENGINES[label,mode] = make(PLAN, label, mode)
    eng = ENGINES[label,mode]
    items = [(i, Position.from_dict(REF['roots'][i]['pos'])) for i in job['indices'][LANE::WIDTH]]
    eng.search(items[0][1], max_nodes=WARM)
    BARRIER.wait(60)
    start = time.perf_counter()
    raw = [(i, eng.search(p, max_nodes=CAP).to_dict()) for i,p in items]
    end = time.perf_counter()
    BARRIER.wait(60)
    rows = []
    for i, d in raw:
        require(d['root_restored'] and d['cache_stats']['restored'] and
                d['tt_capacity'] == 50000 and d['den_extension_plies'] == 2, 'search switches')
        rows.append(dict(index=i, nodes=d['nodes'], evals=d['evaluations'], depth=d['completed_depth'],
                         seconds=d['seconds'], semantic=q16.semantic(d), stats=d['cache_stats'],
                         sample=d if i == 0 and job['rep'] == 1 else None))
    return dict(lane=LANE, cpu=CPU, start=start, end=end, rows=rows,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def measure(pool, job):
    require(shutil.disk_usage(OUT).free > 2**30, 'disk')
    runs = []
    for mode in job['order']:
        before = environment()
        lanes = pool.map_async(worker, [(job, mode)]*WIDTH, chunksize=1).get(timeout=100)
        lanes.sort(key=lambda v: v['lane'])
        runs.append(dict(mode=mode, before=before, after=environment(), lanes=lanes,
                         wall=max(a['end'] for a in lanes)-min(a['start'] for a in lanes)))
    return dict(job=job, runs=runs)


def verify(doc, job, cpus, gold, counts):
    require(doc['job'] == job and [r['mode'] for r in doc['runs']] == job['order'], 'block keys')
    for run in doc['runs']:
        lanes = run['lanes']
        require([a['cpu'] for a in lanes] == cpus and run['wall'] > 0 and
                run['wall'] == max(a['end'] for a in lanes)-min(a['start'] for a in lanes), 'timing')
        for lane, a in enumerate(lanes):
            require(a['lane'] == lane and a['end'] > a['start'] and
                    [x['index'] for x in a['rows']] == job['indices'][lane::WIDTH], 'lane coverage')
            for x in a['rows']:
                i = x['index']
                require(x['semantic'] == gold[job['label']][i]['semantic_sha256'] and
                        x['stats'] == counts[job['label'],run['mode'],i], (job['key'], run['mode'], i))


def timing(run=False):
    plan, gate_id = gate()
    cpus = cores()[:WIDTH]
    require(len(cpus) == WIDTH and cpus == plan['old']['cpus'], 'need original 12 cores')
    jobs = schedule()
    cfg = dict(gate=gate_id, speed_code=sha(Path(__file__).read_bytes()), cpus=cpus,
               cap=CAP, width=WIDTH, repetitions=REPS, warm_per_lane=WARM, jobs=jobs,
               metric='median paired whole-round wall ratio per seed, then equal geometric mean',
               scope='historical roots only, no promotion')
    if run:
        seal(OUT/'schedule.json', cfg)
    require(read(OUT/'schedule.json') == cfg, 'schedule mismatch')
    pin = sha(dump(cfg))
    gold = {l: oracle_data(plan['old'], l, CAP)['rows'] for l in LABELS}
    counts = {(l,d['mode'],r['index']):r['stats'] for l in LABELS
              for d in read(OUT/'gate'/(l+'.json.gz')) if d['variant'] == 'speed' for r in d['rows']}
    folder = OUT/'blocks'
    docs = []
    pool = None
    ctx = mp.get_context('spawn')
    try:
        for job in jobs:
            def compute():
                nonlocal pool
                if pool is None:
                    lanes = ctx.Queue()
                    for i, cpu in enumerate(cpus):
                        lanes.put((i, cpu))
                    pool = ctx.Pool(WIDTH, initializer=initialize, initargs=(plan, ctx.Barrier(WIDTH), lanes))
                doc = measure(pool, job)
                try:
                    verify(doc, job, cpus, gold, counts)
                except ValueError:
                    seal(OUT/'failures'/(job['key']+'-'+str(time.time_ns())+'.json.gz'), doc)
                    raise
                return doc
            path = folder/(job['key']+'.json.gz')
            record = cached(path, sha(dump([pin,job])), compute if run else None)
            verify(record, job, cpus, gold, counts)
            docs.append(record)
            if run:
                atomic(OUT/'STATE.json', dump(dict(phase='measured' if len(docs)==len(jobs) else 'timing',
                                                  complete=len(docs), total=len(jobs), last=job['key'])))
                if len(docs)%6 == 0:
                    print(time.strftime('%T'), job['key'], len(docs), '/', len(jobs), flush=True)
    finally:
        if pool:
            pool.terminate()
            pool.join()
    require({p.name for p in folder.glob('*.receipt')} ==
            {j['key']+'.json.gz.receipt' for j in jobs}, 'unexpected receipt')
    return plan, cfg, docs


if __name__ == '__main__':
    timing(True)

