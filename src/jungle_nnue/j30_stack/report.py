"""Archive verified J30 Stack historical results, including an offline independent check."""
import csv
import io
import json
import math
import statistics as stats
import tempfile
from pathlib import Path
import zipfile

import numpy as np

from jungle_nnue.j30_int.base import ROOT, dump, sha, read, require, atomic
from jungle_nnue.j30_int.verify import oracle_data
from .build import CAP, HERE, LABELS, OUT, PATCH, PATHS
from .speed import REPS, timing
from .audit import verify


def csv_bytes(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def summarize(docs):
    blocks, rounds = [], []
    ratios = {}
    for label in LABELS:
        for rep in range(1,REPS+1):
            for mode in PATHS:
                runs = [(d['job']['key'],r) for d in docs if d['job']['label'] == label
                        and d['job']['rep'] == rep for r in d['runs'] if r['mode'] == mode]
                require(len(runs) == 6, 'block count')
                wall = sum(r['wall'] for key,r in runs)
                rows = [x for key,r in runs for a in r['lanes'] for x in a['rows']]
                require(sorted(x['index'] for x in rows) == list(range(144)), 'round coverage')
                for key, r in runs:
                    blocks.append(dict(label=label,rep=rep,mode=mode,block=key,wall_s=r['wall'],
                                       nodes=sum(x['nodes'] for a in r['lanes'] for x in a['rows'])))
                nodes = sum(x['nodes'] for x in rows)
                evals = sum(x['evals'] for x in rows)
                p50,p95,p99 = np.percentile([x['seconds']*1000 for x in rows],[50,95,99])
                ratios[label,mode,rep] = 144/wall
                counters = {k:sum(x['stats'].get(k,0) for x in rows) for k in
                            ('full_views','delta_views','leaf_forward','middle_forward','backward','ready',
                             'full_rows','delta_rows','mirror_boundary','copy_bytes','feature_extractions')}
                rounds.append(dict(label=label,rep=rep,mode=mode,wall_s=wall,roots_s=144/wall,
                                   ratio=ratios[label,mode,rep]/ratios[label,'FULL',rep],
                                   nodes=nodes,evals=evals,nps=nodes/wall,depth=stats.mean(x['depth'] for x in rows),
                                   p50_ms=p50,p95_ms=p95,p99_ms=p99,leaf_rate=counters['leaf_forward']/(2*evals),
                                   **counters))
    score, lines = {}, {}
    for a,b in [('FULL','LOCAL'),('FULL','LAST'),('LAST','LOCAL')]:
        key = b+'_vs_'+a
        lines[key] = {l:[ratios[l,b,k]/ratios[l,a,k] for k in range(1,REPS+1)] for l in LABELS}
        score[key] = math.sqrt(math.prod(stats.median(line) for line in lines[key].values()))
    return dict(score=score,ratios=lines), rounds, blocks


def package():
    plan,cfg,docs = timing()
    summary,rounds,blocks = summarize(docs)
    report = ROOT/'docs/experiments/rl-j30-stack/parallel.md'
    require(sha(dump(cfg)) in report.read_text(), 'wrong report')
    files = {'00-RESULTS.md':report.read_bytes(), 'build.json':dump(plan),
             'reference.json':dump({l:[r['semantic_sha256'] for r in oracle_data(plan['old'],l,CAP)['rows']]
                                     for l in LABELS}), 'summary.json':dump(summary), 'rounds.csv':csv_bytes(rounds),
             'blocks.csv':csv_bytes(blocks), 'audit.py':(HERE/'audit.py').read_bytes()}
    for name in ('schedule.json','gate.json','regression.log'):
        files[name] = (OUT/name).read_bytes()
    for name in read(OUT/'gate.json')['results']:
        key = f'gate/{name}.json.gz'
        files[key] = (OUT/key).read_bytes()
    for job in cfg['jobs']:
        key = 'blocks/'+job['key']+'.json.gz'
        files[key] = (OUT/key).read_bytes()
    for p in [PATCH, ROOT/'scripts/j30_stack.sh', ROOT/'tests/test_j30_stack.py',
              *(HERE/(n+'.py') for n in ('__init__','native','build','gate','speed','report','audit'))]:
        files['source/'+str(p.relative_to(ROOT))] = p.read_bytes()
    files['SHA256SUMS'] = ''.join(f'{sha(v)}  {k}\n' for k,v in sorted(files.items())).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for k,v in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(k,(2026,12,23,0,0,0)),v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp, zipfile.ZipFile(buf) as z:
        require(z.testzip() is None and set(z.namelist()) == set(files), 'archive')
        z.extractall(tmp)
        verdict = verify(Path(tmp))
    out = OUT/'J30-stack-parallel-review-20261223.zip'
    payload = buf.getvalue()
    if out.exists():
        require(out.read_bytes() == payload, 'conflicting review archive')
    else:
        atomic(out,payload)
    for name in ('summary.json','rounds.csv','blocks.csv'):
        atomic(OUT/name,files[name])
    receipt = dict(path=str(out.relative_to(ROOT)),size=len(payload),sha256=sha(payload),verified=verdict)
    atomic(OUT/'review.json',dump(receipt))
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    package()

