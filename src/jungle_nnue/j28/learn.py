"""Independent Adam trajectories with prefix exports and identical initialization."""
import gc
import time
from collections import Counter
import streams
from ..c23.logic import (pool,replay,order,digest,fingerprint,position_hash,slots)
from .common import (jobs,OUT,CFG,C25,read,sha,write,require,SEEDS,ctl,saved,load,lock,check)


def rank(rows):
    return sorted(rows,key=lambda r:(digest(f"20261223|train|{r['family']}|{r['id']}"),r['ply'],r['id']))


def sample(p,q,z,f,origin,loop=None):
    return dict(id=position_hash(p),state=p.to_dict(),side=p.side,ply=p.ply,q=q,z=z,
                family=f,origin=origin,cycle=loop)


def samples(g,rows,loop):
    return [sample(g.positions[r['ply']],r['q'],r['z'],r['family'],'main',loop) for r in rows]


def store(name,rows):
    folder=OUT/'samples'
    p=folder/(name+'.gz')
    if not p.exists():
        saved(p,rows)
    else:
        require(jobs.get(p)==rows,'sample reconstruction')
    n=len(rows)
    info=dict(rows=n,distinct=len({r['id'] for r in rows}),families=len({r['family'] for r in rows}),
              outcome=Counter(str(r['z']) for r in rows),origin=Counter(r['origin'] for r in rows),
              pieces=Counter(str(sum(bool(v) for v in r['state']['board'])) for r in rows),
              phase=Counter(str(r['ply']//50) for r in rows),
              cycle=Counter('none' if r['cycle'] is None else 'before' if r['ply']<r['cycle'] else 'after' for r in rows),
              sha=sha(p))
    info['repeat_rate']=1-info['distinct']/n
    lock(folder/(name+'.json'),info)
    return info


def recover27(limit):
    ledger=load(C25/'ledger.gz',read(C25/'indices.json')['ledger'])
    entries=[r for r in ledger if r['split']=='train' and r['accepted']]
    rows={s:[] for s in SEEDS}
    seen=set()
    for i in range(0,len(entries),3):
        check(limit)
        used=set()
        for r in entries[i:i+3]:
            x=load(C25/'raw/train'/(r['key']+'.json.gz'),r['sha'])
            kept=[a for a in pool(x)[0] if a['key'] not in seen]
            require(len(kept)==r['eligible'],'C25 pool')
            used.update(a['key'] for a in kept)
            if x['seed']:
                g=replay(x)
                best=rank(kept)[:64]
                first=streams.first_loop([(p.board,p.side) for p in g.positions])
                rows[x['seed']].append(samples(g,best,first[2] if first else None))
        seen.update(used)
        if i%384==0:
            ctl.tick(f'C27 重建共同族 {i//3}/1024')
    for s in SEEDS:
        old=load(C25/f'self-{s}.gz',read(C25/'indices.json')[f'self-{s}'])
        flat=[r for group in rows[s] for r in group[:16]]
        require(len(flat)==len(old)==16384 and all(all(v[k]==r[k] for k in ('id','state','q','z','family','ply'))
                     for v,r in zip(flat,old)),'prefix')
        for n in (16,32,64):
            seq=[r for group in rows[s] for r in streams.expand(group,n)]
            info=store(f'p{n}-{s}',seq)
            if n==64:
                require(info['distinct']=={2521:63232,2522:63300}[s],'C27 distinct')
    write(OUT/'ready27.json',dict(lines=SEEDS))


def trajectory(source,seed,exports,limit):
    import torch
    from ..c23 import fit
    from ..c25.pipeline import restore_parent
    name=f'{source}-{seed}'
    folder=OUT/'fit'/name
    folder.mkdir(parents=True,exist_ok=True)
    stats=read(OUT/'samples'/(name+'.json'))
    steps=max(exports)
    n=stats['rows']
    ids=[order(n,seed+i*100000) for i in range(steps*16//n)]
    require(len(ids)*n==steps*16,'epochs')
    params=dict(source=source,seed=seed,steps=steps,order=[fingerprint(z) for z in ids],lam=.5,
                initial=CFG['sources'][str(seed)]['initial'],optimizer=fit.OPT,batch=16,power=2.5,
                freeze=sha(OUT/'freeze.json'),index=stats['sha'],dev=CFG['dev'],exports=exports)
    lock(folder/'config.json',params)
    key=fingerprint(params)
    def result(step):
        d=OUT/'models'/f'{exports[step]}-{seed}'
        r=read(d/'result.json')
        require(r['key']==key and r['step']==step and all(sha(fit.ROOT/v['path'])==v['sha256'] for v in r['ref'].values())
                and all(sha(d/'native'/k)==h for k,h in r['hashes'].items()),'model')
        if exports[step]=='B1':
            require(r['weights']==CFG['sources'][str(seed)]['B1_weights'],'B1 reproduction')
        return r['ref']
    paths=sorted(folder.glob('step-*.json'))
    for p in paths:
        require(read(p)['key']==key and sha(p.with_suffix('.pt'))==read(p)['sha256'],'checkpoint')
    if not paths or read(paths[-1])['step']!=steps or not all((OUT/'models'/f'{a}-{seed}'/'result.json').exists() for a in exports.values()):
        check(limit)
        ctl.tick('加载 '+name,pending_job=name)
        base=fit.baseline()
        restore_parent(base,seed)
        m,opt=fit.start(base,seed)
        norm=sum(float(v.detach().square().sum()) for v in base.parameters())**.5
        dev=jobs.get(C25/'dev.gz')
        dev_data=fit.tensors(dev)
        rows=load(OUT/'samples'/(name+'.gz'),stats['sha'])
        data=fit.tensors(rows)
        state=fit.restore(paths[-1].with_suffix('.pt'),key,m,opt) if paths else dict(step=0,trace=[],metrics={},examples=[])
        trace,metrics,examples=state['trace'],state['metrics'],state['examples']
        if not metrics:
            metrics['0']=fit.dev_metrics(m,dev_data,dev)
        def export(step):
            arm=exports[step]
            d=OUT/'models'/f'{arm}-{seed}'
            d.mkdir(exist_ok=True,parents=True)
            if not (d/'result.json').exists():
                w=fit.weight_hash(m)
                out=fit.export(d,m,dev,dict(arm=arm,seed=seed,step=step,weights_sha256=w,binding=key))
                write(d/'result.json',dict(**out,weights=w,key=key,step=step,metrics=metrics,first=examples))
            result(step)
            ctl.s['complete']['exports']=len(list((OUT/'models').glob('*/result.json')))
            ctl.tick(f'{arm}-{seed} 导出已核对',d/'result.json')
        if state['step'] in exports:
            export(state['step'])
        t=time.monotonic()
        for i in range(state['step'],steps):
            check(limit)
            e,j=divmod(i*16,n)
            idx=ids[e][j:j+16]
            if i==0:
                with torch.no_grad():
                    pred=m(*(x[idx] for x in data[:3])).softmax(1).tolist()
                for v,k in zip(pred,idx):
                    r=rows[k]
                    y=(r['q']+r['z'])/2
                    examples.append(dict(id=r['id'],q=r['q'],z=r['z'],p=v,y=y,loss=abs(v[0]+.5*v[2]-y)**2.5))
            vals=fit.update(m,opt,data,idx,.5)
            if not i:
                require(abs(sum(z['loss'] for z in examples)/16-vals[0])<1e-6,'batch loss')
                examples[0]['batch_loss']=vals[0]
            step=i+1
            if step%64==0:
                drift=sum(float((p.detach()-q.detach()).square().sum()) for p,q in zip(m.parameters(),base.parameters()))**.5/norm
                trace.append([step,*vals,drift,time.monotonic()-t])
                if step%256==0:
                    metrics[str(step)]=fit.dev_metrics(m,dev_data,dev)
                p=fit.save(folder,key,m,opt,step,trace,metrics,examples)
                write(folder/'curve.json',dict(metrics=metrics,columns=['step','loss','gradient','q','z','drift','session_s'],trace=trace))
                ctl.tick(f'{name} 更新 {step}/{steps}',p)
                if step in exports:
                    export(step)
    return {f'{arm}-{seed}':result(step) for step,arm in exports.items()}


def train(plan,limit,label):
    s=jobs.native_spec()
    for source,steps in plan.items():
        for seed in SEEDS:
            s['models'].update(trajectory(source,seed,steps,limit))
            gc.collect()
    lock(OUT/(label+'-roster.json'),s)
    return s
