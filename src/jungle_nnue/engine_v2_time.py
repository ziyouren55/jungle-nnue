"""Small paired time sweep with fixed M1 and a hard 100-game schedule."""
from collections import defaultdict
from statistics import mean, median
import multiprocessing as mp
import subprocess
import sys

from . import engine_v2_field as f
from .engine_v2_screen import ROOT, RUNS, read, require, fingerprint, _write, Session

BASE = RUNS/'v2-time-sweep-v1'
SOURCES = ('v2-baseline-v1', 'v2-field-v1', 'v2-vector-field-v1')


def schedule():
    books = {}
    for folder in SOURCES:
        indices = read(RUNS/folder/'accepted.json')
        book = read(RUNS/folder/'protocol.json')['openings']
        books[folder] = [book[i] for i in indices]
    rows = []
    def pair(source, index, opponent, budget):
        opening = books[source][index]
        for side in (1, -1):
            for name in ('new', 'old'):
                seats = [name, opponent]
                if side < 0:
                    seats.reverse()
                rows.append(dict(source=source, index=index, opening=opening, ms=budget,
                                 opponent=opponent, arm=name, side=side, seats=seats))
    for j in range(4):
        for k in range(4):
            pair(SOURCES[2], k, 'D10', (100,350,500,1000)[(j+k)%4])
    for source in SOURCES:
        for i in range(3):
            pair(source, i, 'misty', 100)
    require(len(rows)==100 and len({fingerprint(r) for r in rows})==100, 'schedule')
    return rows


def summarize(plan):
    groups = defaultdict(list)
    for i,row in enumerate(plan):
        game = f.load(i)
        turns = game['turns']
        ours = [t for t in turns if t['actor']==row['arm']]
        theirs = [t for t in turns if t['actor']==row['opponent']]
        key = (row['source'],row['opponent'],row['ms'],row['arm'])
        groups[key].append(dict(id=i, opening=row['index'], side=row['side'],
            value=game['outcome']['winner']*row['side'], reason=game['outcome']['reason'],
            nodes=sum(t['result']['nodes'] for t in ours),
            depth=sum(t['result']['completed_depth'] for t in ours),
            ours=[t['elapsed'] for t in ours], theirs=[t['result']['seconds'] for t in theirs]))
    results = []
    for key, games in sorted(groups.items()):
        a = [s for g in games for s in g['ours']]
        b = [s for g in games for s in g['theirs']]
        w,d,l = [sum(g['value']==v for g in games) for v in (1,0,-1)]
        results.append(dict(source=key[0],opponent=key[1],ms=key[2],arm=key[3],
            wdl=[w,d,l],score=(w+d/2)/len(games),ours_ms=1000*mean(a),other_ms=1000*mean(b),
            ours_median=1000*median(a),other_median=1000*median(b),
            nodes=sum(g['nodes'] for g in games)/len(a),depth=sum(g['depth'] for g in games)/len(a),
            games=[{k:v for k,v in g.items() if k not in ('ours','theirs')} for g in games]))
    return results


def run(plan, lease, cpu_cores, gpu_cores):
    ctx = mp.get_context('fork')
    with f.pool(ctx,cpu_cores) as cpu, f.pool(ctx,gpu_cores) as gpu:
        pending = {(gpu if r['opponent']=='D10' else cpu).submit(f.play, i)
                   for i,r in enumerate(plan) if not f.path(i).exists()}
        try:
            while pending:
                done,pending = f.wait(pending,timeout=2,return_when=f.FIRST_COMPLETED)
                for task in done:
                    task.result()
                ids = [i for i in range(len(plan)) if f.path(i).exists()]
                if lease.pulse(done=len(ids), total=len(plan), d10=sum(plan[i]['opponent']=='D10' for i in ids)):
                    return
        except BaseException:
            lease.stop.touch()
            raise
    require(all(f.path(i).exists() for i in range(len(plan))), 'missing games')


def main(action, *, base=BASE, make_plan=schedule, report=summarize, clock=None,
         cpu_cores=(0,2,4,6), gpu_cores=(16,18,20)):
    BASE = base
    if action=='pause':
        (BASE/'STOP').touch()
        return
    if action=='status':
        print(read(BASE/'status.json') if (BASE/'status.json').exists() else 'idle')
        return
    require(action in ('run','verify'), 'action')
    require(not subprocess.check_output(['git','status','--porcelain'], cwd=ROOT),'dirty checkout')
    f.VECTOR = True
    f.BASE = BASE
    f.setup()
    plan = make_plan()
    f.clock_policy = clock
    f.schedule = plan
    f.WIDTH = 1
    f.book = [r['opening'] for r in plan]
    f.blocked = set()  # Intentional historical replay, no reserve games.
    binding = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                   plan=plan, misty=f.BINARY, tier=f.TIER, teacher=f.TEACHER, build=f.sha256_file(f.BUILD),
                   models={k:p['models'][k] for k,p in f.protocols.items()},
                   libraries={k:p['library'] for k,p in f.protocols.items()}, python=sys.version)
    if clock:
        binding.update(tier=dict(depth=24,nodes=5000000,movetime=30000), clock=clock.__module__,
                       cpu_cores=cpu_cores, gpu_cores=gpu_cores)
    f.identity = fingerprint(binding)
    dest = BASE/'protocol.json'
    if dest.exists():
        require(fingerprint(read(dest))==f.identity,'protocol mismatch')
    if action=='run':
        with Session(BASE,f.identity,10800) as lease:
            if not dest.exists():
                _write(dest,binding)
            run(plan,lease,cpu_cores,gpu_cores)
        if read(BASE/'status.json')['state']!='completed':
            return
    require(dest.exists() and read(BASE/'status.json')['state']=='completed','incomplete')
    require(len(list(BASE.glob('game-*.json')))==len(plan), 'game count')
    with mp.get_context('fork').Pool(8) as workers:
        checks = workers.map(f.verify,range(len(plan)),chunksize=1)
    result = dict(identity=f.identity, decisions=sum(x[0] for x in checks), groups=report(plan))
    _write(BASE/'summary.json',result)
    print('verified', result['decisions'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
