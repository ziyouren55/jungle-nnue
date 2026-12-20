"""Frozen complete sixteen-family blocks, seed and colour paired."""
import time
from . import control as ctl
from .control import OUT,CFG,read,sha,write,require
from .logic import digest
from .jobs import task, path, get, validate


def schedule(rows,pairs,stage,freeze):
    n=21194 if stage=='standard' else 3072
    for i in range(0,len(rows),16):
        jobs=[task(r,stage,n,freeze,s,p,a) for r in rows[i:i+16] for p in pairs
              for s in CFG['seeds'] for a in (1,-1)]
        yield sorted(jobs,key=lambda j:digest(j['key']))


def matches(workers,book,freeze):
    tag=sha(OUT/'freeze.json')
    profile=freeze['profile']
    blocks=[]
    def series(stage,pairs,rows,label):
        for i,jobs in enumerate(schedule(rows,pairs,stage,tag)):
            ctl.check()
            k=f'{label}-{i:02}'
            record=OUT/'blocks'/(k+'.json')
            if record.exists():
                old=read(record)
                require(old['jobs']==[j['key'] for j in jobs] and
                        old['hashes']==[sha(path(j)) for j in jobs],'resume block')
            else:
                ctl.tick(f'执行 {label} 第 {i+1} 批',pending_job=k)
                hashes=workers.batch(jobs)
                require(len(jobs)==len(set(j['key'] for j in jobs)),'duplicate')
                write(record,dict(jobs=[j['key'] for j in jobs],hashes=hashes,stage=stage,freeze=tag))
            blocks.append(k)
            ctl.s['complete']['paired_blocks']=len(blocks)
            ctl.s['complete']['matches']=sum(len(read(OUT/'blocks'/(name+'.json'))['jobs']) for name in blocks)
            ctl.tick(f'{label} 已完成 {i+1} 批',record)
    main=book['main'][:profile['match']]
    series('main',CFG['must_play'],main,'must')
    gate=OUT/'standard-gate.json'
    if profile['id']!='S-core':
        series('main',CFG['secondary'],main,'secondary')
        if not gate.exists():
            jobs=[task(r,'highpilot',21194,tag) for r in book['pilot'][48:56]]
            t=time.monotonic()
            workers.batch(jobs)
            high=time.monotonic()-t
            cost=1.3*768*high/8
            now=ctl.elapsed()
            write(gate,dict(seconds=high,projected=cost,at=now,run=cost<=41400-now))
        if read(gate)['run']:
            series('standard',CFG['must_play'],book['standard'],'standard')
    else:
        write(gate,dict(run=False,reason='S-core'))
    write(OUT/'matches.json',dict(blocks=blocks,gate=read(gate),freeze=tag))
