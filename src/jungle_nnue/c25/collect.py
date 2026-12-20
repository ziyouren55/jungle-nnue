"""Admit a family atomically, allowing shared positions within a matched triple."""
from ..c23 import jobs,control as ctl
from ..c23.control import CFG,OUT,require,sha,write,read
from ..c23.history import blocked
from ..c23.logic import pool,replay,slots


def admit(games,protected,cross,seen,historic,collisions):
    kept=[]
    reasons=[]
    for x in games:
        roots,_=pool(x)
        hits={r['key'] for r in roots if r['ply']>16 and r['key'] in historic}
        collisions.update(hits)
        overlap=hits or any((r['ply']>16 and r['key'] in protected) or r['key'] in cross for r in roots)
        rows=[r for r in roots if r['key'] not in seen]
        kept.append(rows)
        reasons.append('imbalance' if x['reject'] else 'protected_root' if overlap else
                       'too_few' if len(rows)<16 else 'accepted')
    if set(reasons)=={'accepted'}:
        seen.update(r['key'] for rows in kept for r in rows)
    return reasons,kept


def collect(workers,book,frozen,history):
    fp=OUT/'indices.json'
    tag=sha(OUT/'freeze.json')
    sources=[('all',0,'H0-H0')]+[(f'self-{s}',s,'G1-G1') for s in CFG['seeds']]
    samples={k:[] for k,_,_ in sources}
    samples['dev']=[]
    if fp.exists():
        lock=read(fp)
        require(lock['freeze']==tag and all(sha(OUT/(k+'.gz'))==lock[k] for k in [*samples,'ledger']),'indices')
        return lock
    protected={k for seq in book.values() for r in seq for k in r['keys']}
    history.update(blocked())
    cross=set()
    collisions=set()
    ledger=[]
    for split in ('dev','train'):
        streams=sources if split=='train' else [('dev',0,'H0-H0')]
        seen=set()
        i=count=0
        target=frozen['profile'][split]
        while count<target:
            ctl.check()
            rows=book[split][i:i+min(24,target-count)]
            require(rows,'queue exhausted')
            work=[jobs.task(r,split,8192,tag,s,pair) for r in rows for _,s,pair in streams]
            hashes=workers.batch(work)
            for j in range(0,len(work),len(streams)):
                group=work[j:j+len(streams)]
                games=[jobs.get(jobs.path(t)) for t in group]
                reasons,kept=admit(games,protected,cross,seen,history,collisions)
                ok=set(reasons)=={'accepted'}
                count+=int(ok)
                for l,((name,_,_),x,roots) in enumerate(zip(streams,games,kept,strict=True)):
                    ledger.append(dict(split=split,family=x['family'],source=name,key=x['key'],sha=hashes[j+l],
                                       reason=reasons[l],accepted=ok,eligible=len(roots)))
                    if ok:
                        g=replay(x)
                        samples[name].extend(dict(r,slot=k,state=g.positions[r['ply']].to_dict())
                                             for k,r in enumerate(slots(roots,split)[0]))
            i+=len(rows)
            batch=OUT/'batches'/f'{split}-{i:05}.json'
            write(batch,ledger[-len(work):])
            ctl.s['complete'][split+'_families']=count
            ctl.tick(f'共同开局 {split} {count}/{target}',batch,pending_job=split)
        cross.update(seen)
    write(OUT/'historical-hits.json',sorted(collisions))
    lock=dict(freeze=tag)
    for k,seq in dict(**samples,ledger=ledger).items():
        p=OUT/(k+'.gz')
        write(p,jobs.compress(seq))
        lock[k]=sha(p)
    write(fp,lock)
    return lock
