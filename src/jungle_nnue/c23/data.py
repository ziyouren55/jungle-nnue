"""Seed-ordered admission, protected prefixes and slot reconstruction."""
from collections import Counter
import time
from . import control as ctl
from .control import OUT, require, read, write, sha
from .jobs import compress, get, task, path
from .logic import family, pool, slots, opening, replay, fingerprint


def queues(seed_base=76400000,segments=None,extra=()):
    from .history import blocked
    protected=blocked()
    protected.update(extra)
    pending={}
    rejected=[]
    for split,index,size in segments or [('main',2,512),('standard',3,64),('pilot',4,56),('dev',1,384),('train',0,4096)]:
        rows=[]
        base=seed_base+index*1000000
        for seed in range(base,base+1000000):
            if seed%100==0:
                ctl.check()
            g=opening(seed)
            if not g:
                rejected.append([split,seed,'terminal'])
                continue
            keys=[family(p) for p in g.positions[9:]]
            if any(k in protected for k in keys):
                rejected.append([split,seed,'protected'])
                continue
            protected.update(keys)
            moves=[m.to_list() for m in g.moves]
            rows.append(dict(seed=seed,id=str(seed),moves=moves,keys=keys,hash=fingerprint(moves)))
            if len(rows)==size:
                break
        require(len(rows)==size,split)
        pending[split]=rows
        ctl.tick(f'锁定 {split} 候选队列')
    return dict(queues=pending,rejected=rejected)


def selection(x,split,protected,cross,seen):
    rows,exc=pool(x)
    if x['reject']:
        return 'imbalance',[],exc
    if any((r['ply']>16 and r['key'] in protected) or r['key'] in cross for r in rows):
        return 'protected_root',[],exc
    keep=[r for r in rows if r['key'] not in seen]
    exc['prior_family']+=len(rows)-len(keep)
    if len(keep)<16:
        return 'too_few',keep,exc
    seen.update(r['key'] for r in keep)
    return 'accepted',keep,exc


def pilot(workers,book):
    started=time.monotonic()
    rows=book['pilot']
    jobs=[task(r,'pilot',8192,ctl.PROTOCOL) for r in rows[:32]]
    workers.batch(jobs)
    from .history import blocked
    keys={k for group in book.values() for r in group for k in r['keys']}
    keys.update(blocked())
    seen=set()
    good=0
    for j in jobs:
        why,_,_=selection(get(path(j)),'pilot',keys,set(),seen)
        good+=why=='accepted'
    require(good>0,'no valid pilot')
    c=time.monotonic()-started
    ctl.s['complete']['pilot']=32
    ctl.tick('测量 3072 节点内赛吞吐')
    timing=[task(r,'timing',3072,ctl.PROTOCOL) for r in rows[32:48]]
    start=time.monotonic()
    workers.batch(timing)
    g=time.monotonic()-start
    import resource
    return dict(c=c/good,g=g/16,valid=good,collect_wall=c,match_wall=g,
                bytes=sum(path(j).stat().st_size for j in jobs+timing),
                rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                tasks={j['key']:sha(path(j)) for j in jobs+timing})


def collect(workers,book,freeze,extra=()):
    lock=OUT/'indices.json'
    if lock.exists():
        out=read(lock)
        for k in ('dev','all','quiet_preferred','ledger','roots','replacements'):
            require(sha(OUT/(k+'.gz'))==out[k],k)
        require(out['freeze']==sha(OUT/'freeze.json'),'binding')
        return out
    protected={k for group in book.values() for r in group for k in r['keys']}
    pilot=set()
    for r in book['pilot'][:32]:
        x=get(path(task(r,'pilot',8192,ctl.PROTOCOL)))
        if not x['reject']:
            pilot.update(family(p) for p in replay(x).positions[16:])
    from .history import blocked
    protected.update(pilot)
    historical=blocked()
    historical.update(extra)
    collisions=set()
    cross=set()
    ledger=[]
    roots=[]
    replacements=[]
    samples=dict(dev=[],all=[],quiet_preferred=[])
    t0=time.monotonic()
    for split in ('dev','train'):
        seen=set()
        count=i=0
        target=freeze['profile'][split]
        while count<target:
            ctl.check()
            rows=book[split][i:i+min(32,target-count)]
            require(rows,'candidate queue exhausted')
            jobs=[task(r,split,8192,ctl.s['freeze_sha256']) for r in rows]
            hashes=workers.batch(jobs)
            for j,h in zip(jobs,hashes):
                x=get(path(j))
                if not x['reject']:
                    collisions.update(k for k in (family(p) for p in replay(x).positions[16:]) if k in historical)
                    protected.update(collisions)
                why,kept,exc=selection(x,split,protected,cross,seen)
                ledger.append(dict(split=split,family=j['family'],key=j['key'],sha=h,reason=why,
                    eligible=len(kept),excluded=exc,result=x['end'],plies=len(x['moves']),seconds=x['seconds']))
                if why!='accepted':
                    continue
                count+=1
                g=replay(x)
                roots.extend(kept)
                a,b=slots(kept,split)
                for k,(u,v) in enumerate(zip(a,b)):
                    def sample(r):
                        return dict(r,slot=k,state=g.positions[r['ply']].to_dict())
                    if split=='dev':
                        samples['dev'].append(sample(u))
                    else:
                        samples['all'].append(sample(u))
                        samples['quiet_preferred'].append(sample(v))
                        if u!=v:
                            replacements.append(dict(slot=k,original=u,replacement=v))
            i+=len(jobs)
            ctl.s['complete'][split+'_families']=count
            batch_file=OUT/'batches'/f'{split}-{i:05}.json'
            write(batch_file,ledger[-len(jobs):])
            ctl.tick(f'按种子顺序采集 {split} {count}/{target}',batch_file,pending_job=split)
        cross.update(seen)
    write(OUT/'historical-hits.json',sorted(collisions))
    pair=lambda k:[(r['family'],r['slot']) for r in samples[k]]
    require(pair('all')==pair('quiet_preferred') and len(set(pair('all')))==freeze['profile']['train']*16,'exposure')
    out=dict(freeze=sha(OUT/'freeze.json'),seconds=time.monotonic()-t0)
    for k,rows in dict(**samples,ledger=ledger,roots=roots,replacements=replacements).items():
        p=OUT/(k+'.gz')
        write(p,compress(rows))
        out[k]=sha(p)
    write(lock,out)
    return out
