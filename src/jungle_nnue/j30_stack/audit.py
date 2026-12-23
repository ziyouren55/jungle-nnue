"""Offline verification of an extracted parallel Stack review. Python stdlib only."""
from collections import defaultdict
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics


def verify(directory):
    def check(ok, why):
        if not ok:
            raise ValueError(why)

    def load(name):
        raw = (directory/name).read_bytes()
        return json.loads(gzip.decompress(raw) if name.endswith('.gz') else raw)

    def sha(name):
        return hashlib.sha256((directory/name).read_bytes()).hexdigest()

    for line in (directory/'SHA256SUMS').read_text().splitlines():
        h, name = line.split('  ', 1)
        check(h == sha(name), name)
    gate = load('gate.json')
    cfg = load('schedule.json')
    check(gate['plan'] == sha('build.json') and cfg['gate'] == sha('gate.json'), 'gate binding')
    check(cfg['width'] == len(set(cfg['cpus'])) == 12 and cfg['cap'] == 8192, 'protocol')
    modes = ('FULL','LAST','LOCAL')
    labels = ('G1-2521','G1-2522')
    hashes = load('reference.json')
    counters = {}
    checks = set()
    interrupted = 0
    for name, h in gate['results'].items():
        check(h == sha(f'gate/{name}.json.gz'), 'receipt '+name)
    for label in labels:
        for test in load(f'gate/{label}.json.gz'):
            for item in test['interrupts']:
                check(item['restored'], 'cancellation')
                interrupted += 1
            for x in test['rows']:
                i = x['index']
                path = test['mode']
                check(test['label'] == label and x['semantic'] == hashes[label][i], 'signature')
                key = (label,path,i)
                data = x['stats'].copy()
                if path == 'FULL':
                    # Only the frozen FULL diagnostic library has this timer enabled.
                    ns = data.pop('feature_ns')
                    check(ns >= 0 and bool(ns) == (test['variant'] == 'check' and x['evals'] > 0),
                          'FULL timer mode')
                    data['feature_ns'] = 0
                check(counters.setdefault(key,data) == data, 'diagnostic vs speed')
                checks.add((label,path,test['variant'],i))
    check(checks == set(itertools.product(labels,modes,('check','speed'),range(156)))
          and interrupted == 36, 'correctness coverage')
    totals = defaultdict(float)
    coverage = defaultdict(list)
    orders = defaultdict(set)
    roots = 0
    for job in cfg['jobs']:
        doc = load('blocks/'+job['key']+'.json.gz')
        label, rep = job['label'], job['rep']
        check(job == doc['job'] and [r['mode'] for r in doc['runs']] == job['order'], 'job')
        orders[label,rep].add(tuple(job['order']))
        for r in doc['runs']:
            mode = r['mode']
            lanes = r['lanes']
            check([a['cpu'] for a in lanes] == cfg['cpus'], 'lane cpus')
            wall = max(a['end'] for a in lanes)-min(a['start'] for a in lanes)
            check(wall == r['wall'] and wall > 0, 'wall')
            totals[label,rep,mode] += wall
            for lane, a in enumerate(lanes):
                check([x['index'] for x in a['rows']] == job['indices'][lane::12], 'lane jobs')
                for x in a['rows']:
                    i = x['index']
                    check(x['semantic'] == hashes[label][i] and x['stats'] == counters[label,mode,i],
                          'timed search')
                    coverage[label,rep,mode].append(i)
                    roots += 1
    check(roots == 3456 and len(cfg['jobs']) == 48, 'job count')
    for l, k, m in itertools.product(labels, range(1,5), modes):
        check(sorted(coverage[l,k,m]) == list(range(144)), 'root coverage')
        check(orders[l,k] == set(itertools.permutations(modes)), 'unbalanced orders')
    with (directory/'rounds.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
        check(len(rows) == 24, 'rounds')
        for row in rows:
            l, k, m = row['label'], int(row['rep']), row['mode']
            check(float(row['wall_s']) == totals[l,k,m], 'round wall')
            check(math.isclose(float(row['ratio']), totals[l,k,'FULL']/totals[l,k,m]), 'paired ratio')
    scores = {}
    for a,b in [('FULL','LOCAL'),('FULL','LAST'),('LAST','LOCAL')]:
        ratios = [statistics.median(totals[l,i,a]/totals[l,i,b] for i in range(1,5)) for l in labels]
        scores[b+'_vs_'+a] = math.sqrt(math.prod(ratios))
    expected = load('summary.json')['score']
    check(all(math.isclose(x,expected[k],rel_tol=1e-12) for k,x in scores.items()), 'score')
    return dict(gate=len(checks),interruptions=interrupted,timed=roots,score=scores)


if __name__ == '__main__':
    print(verify(Path(__file__).resolve().parent))

