"""Joint, ordered admission and matched replacements."""
from collections import Counter
import time
import streams
from ..c23.logic import replay,family,outcome,fingerprint
from ..c23.history import blocked
from ..c25.collect import admit
from .common import (ctl,OUT,read,write,sha,require,jobs,lock,saved,load,SEEDS,spec,earlier)
from .dispatch import Queue
from .learn import rank,samples,store
from .fork import roots,select


def history(book):
    h=earlier()
    h.update(blocked())
    protected={k for group in book.values() for row in group for k in row['keys']}
    for name in ('speed-*','c27*'):
        for p in (OUT/'raw').glob(name+'/*.json.gz'):
            x=jobs.get(p)
            h.update(family(p) for p in replay(x).positions[17:])
    return h,protected


def datafile(f,s):
    return OUT/'groups'/f'{f}-{s}.gz'


def refresh(stage,begin,count,total,done,records):
    dt=ctl.elapsed()-begin
    size=sum(r['size'] for r in records)
    write(OUT/(stage+'-eta.json'),dict(seconds=dt,count=count,attempted=done,remaining=dt*(total-count)/max(1,count),
        bytes=size,projection=size*total/max(1,count),valid_rate=count/max(1,done)))


def collect(book,policy,tag,h,protected):
    p=OUT/'admission.json'
    if p.exists():
        return read(p)['accepted']
    seen=set()
    accepted=[]
    hits=set()
    ledger=[]
    i=0
    begin=ctl.elapsed()
    q=Queue(spec(),policy['main']['n'])
    try:
        while len(accepted)<4096:
            ctl.check()
            amount=min(32,4096-len(accepted))
            if len(accepted)<64:
                amount=min(amount,64-len(accepted))
            batch=book['train'][i:i+amount]
            require(batch,'main collection exhausted')
            tasks=[jobs.task(r,'train',8192,tag,s,'G1-G1') for r in batch for s in SEEDS]
            rr=q.batch(tasks)
            for j,row in enumerate(batch):
                f=row['id']
                pair=[load(jobs.path(t),r['sha']) for t,r in zip(tasks[2*j:2*j+2],rr[2*j:2*j+2])]
                reasons,kept=admit(pair,protected,set(),seen,h,hits)
                ok=set(reasons)=={'accepted'}
                entry=dict(family=f,reason=reasons,eligible=list(map(len,kept)),accepted=ok,
                           keys=[x['key'] for x in pair],hashes=[r['sha'] for r in rr[2*j:2*j+2]])
                ledger.append(entry)
                if ok:
                    accepted.append(f)
                    hashes=[]
                    for x,rows in zip(pair,kept):
                        g=replay(x)
                        root=roots(g,x['turns'],f,x['seed'])
                        loop=root.get('loop')
                        if not loop:
                            loop=streams.first_loop([(p.board,p.side) for p in g.positions])
                        seq=samples(g,rank(rows)[:64],loop[2] if loop else None)
                        hashes.append(saved(datafile(f,x['seed']),dict(raw=x['key'],rows=seq,roots=root,
                           visited=[family(p) for p in g.positions[16:]],winner=x['end']['winner'])))
                    entry['groups']=hashes
            i+=len(batch)
            file=OUT/'admit'/f'{i:05}.json'
            lock(file,ledger[-len(batch):])
            ctl.s['complete'].update(train_families=len(accepted),train_attempts=i)
            ctl.tick(f'C28 共同族 {len(accepted)}/4096',file)
            if len(accepted)==64 or len(accepted)==4096:
                refresh('main-data',begin,len(accepted),4096,i,[read(jobs.path(jobs.task(r,'train',8192,tag,s,'G1-G1')).with_suffix('.receipt'))
                    for r in book['train'][:i] for s in SEEDS])
    finally:
        q.close()
    write(p,dict(accepted=accepted,hits=sorted(hits),ledger=ledger))
    return accepted


def groups(accepted):
    doc=read(OUT/'admission.json')
    for r in doc['ledger']:
        if r['accepted']:
            f=r['family']
            for seed,h in zip(SEEDS,r['groups']):
                yield f,seed,load(datafile(f,seed),h)


def plan(accepted,tag,chosen,main):
    items={}
    tasks=[]
    for f,s,v in groups(accepted):
        main.update(v['visited'])
        if f not in chosen:
            continue
        x=jobs.get(OUT/'raw/train'/(v['raw']+'.json.gz'))
        opt=v['roots']
        row=dict(roots=opt,paths={},base={})
        for arm in 'UT':
            i=opt[arm]
            if i is None:
                continue
            j=dict(stage='fork',freeze=tag,seed=s,family=f,pair='G1-G1',side=x['turns'][i-16]['side'],
                   nodes=8192,prefix=x['moves'][:i],original=x['moves'][i],source=v['raw'],rank_nodes=512)
            j['key']=fingerprint(j)
            if j['key'] not in row['paths'].values():
                tasks.append(j)
            row['paths'][arm]=j['key']
            row['base'][arm]=outcome(v['winner'],j['side'])
        items[f+'-'+str(s)]=row
    lock(OUT/'fork-plan.json',items)
    return tasks,items


def make_base(accepted,dense):
    for s in SEEDS:
        w=[]
        d=[]
        for f in accepted:
            rows=jobs.get(datafile(f,s))['rows']
            w.extend(rows[:16])
            if f in dense:
                d.extend(streams.expand(rows,64))
        require(len(w)==len(d)==65536,'shape')
        store(f'D-{s}',d)
        store(f'W-{s}',w)
        del d,w


def forks(accepted,h,protected,policy,tag):
    dense,chosen=map(set,streams.choose_families(accepted))
    main=set()
    tasks,items=plan(accepted,tag,chosen,main)
    make_base(accepted,dense)
    h.update(protected)
    begin=ctl.elapsed()
    q=Queue(spec(),policy['main']['n'])
    receipts=[]
    try:
        for i in range(0,1024,64):
            group=set(sorted(chosen,key=int)[i:i+64])
            receipts+=q.batch([j for j in tasks if j['family'] in group])
            r=OUT/'fork-blocks'/f'{i:04}.json'
            lock(r,[[v['key'],v['sha']] for v in receipts])
            ctl.s['complete'].update(fork_families=i+64,unique_branches=len(receipts))
            ctl.tick(f'C29 分支族 {i+64}/1024',r)
            if i in (0,960):
                refresh('fork',begin,i+64,1024,i+64,receipts)
    finally:
        q.close()
    checks={r['key']:r['sha'] for r in receipts}
    info={}
    for s in SEEDS:
        seen={a:set() for a in 'UT'}
        counts=Counter()
        hist=Counter()
        hits=Counter()
        slots={a:[] for a in 'UT'}
        rows=jobs.get(OUT/'samples'/f'W-{s}.gz')
        diff=0
        for i,f in enumerate(accepted):
            base=rows[i*16:i*16+16]
            alt={'U':[],'T':[]}
            if f in chosen:
                opt=items[f+'-'+str(s)]
                counts[opt['roots']['mode']]+=1
                counts['different_roots']+=opt['roots']['U']!=opt['roots']['T']
                raw={k:load(OUT/'raw/fork'/(k+'.json.gz'),checks[k]) for k in set(opt['paths'].values())}
                for x in raw.values():
                    counts['candidate_count']+=len(x['ranks'])
                    counts['rank_nodes']+=sum(v[1] for r in x['ranks'] for v in r['attempts'])
                    counts['continuation_nodes']+=sum(r['nodes'] for r in x['turns'])
                    counts['rank_failed']+=not x['forced']
                opt['diagnostic']={}
                if all(x['forced'] for x in raw.values()):
                    for a,k in opt['paths'].items():
                        seq,diag=select(raw[k],main,h,seen[a],hits)
                        alt[a]=seq
                        opt['diagnostic'][a]=diag
                        counts[a+'_'+opt['base'][a]+diag['result']]+=1
                        counts[a+'_again']+=diag['again']
                        counts[a+'_valid']+=1
            _,u,t,k=streams.assign(base,alt['U'],alt['T'])
            if f in chosen:
                hist[str(k)]+=1
                opt['k']=k
            slots['U'].extend(u)
            slots['T'].extend(t)
            diff+=sum((x['id'],x['q'],x['z'])!=(y['id'],y['q'],y['z']) for x,y in zip(u,t))
        for a,seq in slots.items():
            store(f'{a}-{s}',seq)
        changed=sum(int(k)*v for k,v in hist.items())
        info[str(s)]=dict(counts=counts,k=hist,hits=hits,effective=1024-hist['0'],replaced=changed,different=diff,
                          low_contrast=diff<2048,rows_per_1000_nodes=2000*changed/max(1,counts['rank_nodes']+counts['continuation_nodes']))
        del slots,rows
    write(OUT/'forks.json',items)
    lock(OUT/'contrast.json',info)
    return info
