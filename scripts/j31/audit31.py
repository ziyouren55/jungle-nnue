"""Independent compact J31 review audit. Python 3.10+ with NumPy, no engine or weights."""
from pathlib import Path
import csv,hashlib,json
from collections import Counter
import numpy as np

def need(v):
    if not v: raise ValueError('invalid J31 evidence')

def summarize(rows,ids):
    data={i:{} for i in ids}
    need(len(data)==len(ids)==256)
    cells=[(s,q) for s in (2521,2522) for q in (1,-1)]
    for r in rows:
        cell=int(r['seed']),int(r['side'])
        z=data[r['family']]
        need(cell in cells and cell not in z)
        z[cell]={'W':1,'D':.5,'L':0}[r['result']]
    a=np.array([[data[i][cell] for cell in cells] for i in ids])
    x=a.mean(axis=1)
    rng=np.random.default_rng(319104)
    scores=np.concatenate([x[rng.integers(256,size=(200,256))].mean(axis=1) for _ in range(100)])
    return dict(score=float(x.mean()),ci=np.quantile(scores,[.025,.975]).tolist(),WDL=[sum(r['result']==v for r in rows) for v in 'WDL'],
            seed={str(s):float(a[:,i:i+2].mean()) for i,s in ((0,2521),(2,2522))},
            color={str(c):float(a[:,i::2].mean()) for i,c in enumerate((1,-1))})

def audit(root):
    def read(name):return json.loads((root/name).read_bytes())
    names=set()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,k=line.split('  ',1)
        need(k not in names and '..' not in Path(k).parts and not Path(k).is_absolute())
        names.add(k)
        need(h==hashlib.sha256((root/k).read_bytes()).hexdigest())
    need(names=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'SHA256SUMS' and '__pycache__' not in p.parts})
    c=read('host/calibration.json')
    widths=[int(q['tag'].split('-')[1]) for q in c['trials'] if q['tag'].startswith('adjusted') and q['valid']]
    need(c['chosen']==max(widths,default=None))
    summary=read('summary.json')
    for key in ['old','new']:
        d=read('host/shadow-'+key+'.json')
        t=d['summary']
        need(len(d['rows'])==t['families']==256)
        need(sum(x['flag'] for x in d['rows'])==t['protected'])
        need(sum(x['accepted'] for x in d['rows'])==t['accepted'])
        need(not any(x['flag'] and x['accepted'] for x in d['rows']))
    if c['chosen']:
        with (root/'host/clock.csv').open(newline='') as f:
            values=summarize(list(csv.DictReader(f)),read('host/families.json'))
        need(values==summary['match'])
    print('J31 audit OK',len(names),c['chosen'],summary['match'])

if __name__=='__main__':audit(Path(__file__).resolve().parent)
