"""Supplement: all missed top-three improvements and paired A, fixed 2M."""
from .c22 import OUT, read, branch, e, c, time, sha, save, require, f


def run():
    c.OUT=OUT
    c.start=time.monotonic()
    c.deadline=c.start+2000
    e.setup()
    orig=read(OUT/'manifest.json')['binding']
    require(f.searchers['H0'].identity==orig['identities']['H0'],'identity')
    todo=[]
    for row in read(OUT/'book.json')['rows']:
        k=row['id']
        if not (OUT/'done'/('top'+k+'.json')).exists():
            continue
        d=read(OUT/'decisions'/(k+'.json'))
        m=d['choice']['moves']
        y={a:read(OUT/'branches'/f'{k}-T100-{m[a][0]}-{m[a][1]}.json')['result']
           for a in ('A','G','S1','S2','S3')}
        missed=[a for a in ('S1','S2','S3') if y[a]>max(y['A'],y['G'])]
        if missed:
            todo.extend((row,a,m[a]) for a in ['A']+missed)
    jobs=[(r['id'],a,m) for r,a,m in todo]
    require(len(jobs)==13 and len({k for k,a,m in jobs})==5,'scope')
    if (OUT/'extra2.json').exists():
        require(read(OUT/'extra2.json')['hash']==sha(jobs),'schedule')
    else:
        save('extra2.json',dict(jobs=jobs,hash=sha(jobs)))
    # Keep the original experiment clock independent of this supplement.
    previous=read(OUT/'clock.json')
    try:
        for row,a,move in sorted(todo,key=lambda t:sha([t[0]['id'],t[2]])):
            d=read(OUT/'decisions'/(row['id']+'.json'))
            branch(row,d,move,'M2')
    finally:
        save('extra-clock.json',dict(seconds=time.monotonic()-c.start))
        save('clock.json',previous)


if __name__=='__main__':
    run()
