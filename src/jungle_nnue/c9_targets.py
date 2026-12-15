"""Frozen H0 targets and strictly separate trajectory domains."""
import random,math
from collections import defaultdict
from statistics import mean
import torch
from .c9_diagnosis import ROOT,BASE,OLD,CFG,D,features
from .c3_rollouts import read,label,write_rows,MODEL_SPEC
from .c3_training import starting_weights,read_jsonl
from .c8_training import record,target
from .engine.verification import digest,replay,independent_outcome
from .engine.rules import Position
from .restart_matches import _binding,_family,_write
from .pikafish_transfer.relation_model import RelationNetwork,tensors
from .value_training import weight_hash

DATA=BASE/'data'
T=BASE/'targets'
NS=(1,4,8,16)
def align(p,a,b):
    assert a in (-1,1) and b in (-1,1) and len(p)==3
    assert min(p)>=0 and math.isclose(sum(p),1,abs_tol=1e-6)
    return list(p) if a==b else [p[1],p[0],p[2]]

def mix(a,b,beta):
    assert 0<=beta<=1
    return [(1-beta)*x+beta*y for x,y in zip(a,b)]

def average(v):
    return [mean(x) for x in zip(*v)]

def returns(states,i,winner,n,lookup):
    start=states[i]
    if i+n>=len(states)-1:
        outcome=independent_outcome(states[-1])
        if not outcome or outcome['winner']!=winner:raise ValueError('missing terminal')
        return label(winner,start['side']),None
    s=states[i+n]
    assert s['ply']==start['ply']+n and s['side']==start['side']*(-1)**n
    k=digest(s)
    return align(lookup[k],s['side'],start['side']),k

def infer(states):
    c6=read(_binding(ROOT,CFG['c6_config']))
    parent=read(_binding(ROOT,c6['parent']))
    torch.set_num_threads(parent['training']['torch_threads'])
    init,h=starting_weights(ROOT,parent)
    spec={**MODEL_SPEC,'hidden':512}
    model=RelationNetwork(spec,seed=1729)
    model.load_state_dict(init)
    model.eval()
    keys=list(states)
    preds={}
    with torch.inference_mode():
        for i in range(0,len(keys),128):
            ks=keys[i:i+128]
            x=tensors([record({'state':states[k]},[0.,0.,1.]) for k in ks],spec)[0]
            preds.update(zip(ks,model(*x).softmax(1).tolist()))
    assert weight_hash(model)==h
    _write(T/'bootstrap.json',dict(weights=h,predictions=preds))
    return preds

def build():
    DATA.mkdir(exist_ok=True)
    T.mkdir(exist_ok=True)
    rng=random.Random(1729)
    roots=list(read_jsonl(OLD/'data/selected-roots.jsonl'))
    ref={r['id']:r for r in roots}
    paths={}
    groups=defaultdict(list)
    fams={'train':set(),'dev':set()}
    for j,r in enumerate(read_jsonl(OLD/'rollouts/main-index.jsonl')):
        assert r['verified'] and r['policy_id']=='low' and r['model_sha256']==read(D/'players.json')['H0']['sha256']
        game=read(_binding(ROOT,r))
        states=replay(game['log'])
        row=ref[r['root_id']]
        assert states[0]==row['state'] and r['split']==row['split'] and r['group_id']==row['group_id']
        assert len(states)==r['plies']+1 and game['log']['result']['winner']==r['winner']
        assert r['wld']==label(r['winner'],states[0]['side'])
        groups[row['id']].append(r)
        paths[r['path']]=states
        fams[row['split']].update(game['families'])
        if j%200==0:print('replayed',j,flush=True)
    assert not fams['train']&fams['dev'] and len(paths)==1280
    for records in groups.values():
        records.sort(key=lambda r:r['replicate_id'])
        assert [r['replicate_id'] for r in records]==list(range(8))
    blocked=set(read(D/'match-families.json'))
    assert not blocked&fams['train']
    # Unused C5 development games, disjoint from R and each other.
    used={r['group_id'] for r in roots}
    dev,hold=[],[]
    seen=blocked|fams['dev']|fams['train']
    for r in read_jsonl(OLD/'data/dev-pool.jsonl'):
        if r['group_id'] in used:continue
        used.add(r['group_id'])
        log=read(_binding(ROOT,r['history_ref']))['log']
        states=replay(log)
        dest=hold if len(hold)<64 else dev
        take=12 if dest is hold else 20
        ids=list(range(16,len(states)-1))
        for i in rng.sample(ids,min(take,len(ids))):
            s=states[i]
            f=_family(Position.from_dict(s))
            if f in seen:continue
            seen.add(f)
            dest.append(dict(id=digest(s),state=s,group_id=r['group_id'],family=f,history_ref=r['history_ref'],
                             z=label(log['result']['winner'],s['side']),policy=r['opponent']))
    write_rows(DATA/'W-dev.jsonl',dev[:512])
    write_rows(DATA/'holdout.jsonl',hold)
    train=[r for r in roots if r['split']=='train']
    ordered=read(OLD/'training/main/sampler.json')['roots']['main']
    assert [r['id'] for r in train]==ordered
    # Sample without replacement by board family and round robin by source.
    pool=defaultdict(list)
    occupied=blocked|fams['dev']|{r['family'] for r in roots}
    for r in train:
        for rec in groups[r['id']][:4]:
            states=paths[rec['path']]
            for i in range(rng.randint(1,4),len(states)-1,4):
                state=states[i]
                f=_family(Position.from_dict(state))
                if f in occupied:continue
                occupied.add(f)
                pool[r['id']].append((rec,i,f))
    for values in pool.values():rng.shuffle(values)
    wide=[]
    taken=defaultdict(int)
    for turn in range(64):
        ids=list(pool)
        rng.shuffle(ids)
        for k in ids:
            while pool[k]:
                r,i,f=pool[k].pop()
                if taken[r['path']]>=20:continue
                taken[r['path']]+=1
                state=paths[r['path']][i]
                wide.append(dict(id=digest(state),group_id=r['group_id'],state=state,split='train',family=f,
                                 origin=k,offset=i,path=r['path'],replicate_id=r['replicate_id']))
                break
        if len(wide)>=2048:break
    wide=wide[:2048 if len(wide)>=2048 else 512 if len(wide)>=512 else 0]
    print('W',len(wide),'dev',len(dev),'hold',len(hold),flush=True)
    tasks=[]
    future={}
    for row in roots+wide:
        offset=row.get('offset',0)
        recs=groups[row['id']][:4] if 'origin' not in row else [groups[row['origin']][row['replicate_id']]]
        for r in recs:
            states=paths[r['path']]
            assert states[offset]==row['state']
            tasks.append((row,r,offset))
            for n in (0,*NS):
                if offset+n<len(states)-1:
                    s=states[offset+n]
                    future[digest(s)]=s
    lookup=infer(future)
    labels=defaultdict(list)
    details=[]
    for row,r,i in tasks:
        states=paths[r['path']]
        z=label(r['winner'],states[i]['side'])
        td={str(n):returns(states,i,r['winner'],n,lookup) for n in NS}
        sample=dict(root_id=row['id'],offset=i,path=r['path'],sha256=r['sha256'],replicate_id=r['replicate_id'],
                    mc=z,td=td,terminal_ply=states[-1]['ply'],winner=r['winner'],side=states[i]['side'])
        details.append(sample)
        labels[row['id']].append(sample)
    write_rows(T/'trajectories.jsonl',details)
    original={r['root_id']:r['q'] for r in read_jsonl(OLD/'training/main/labels.jsonl') if r['arm']=='MC4'}
    for row in roots+wide:
        items=labels[row['id']]
        mc=average([x['mc'] for x in items])
        td={str(n):average([x['td'][str(n)][0] for x in items]) for n in NS}
        row.update(mc=list(map(float,mc)),td=td,flags=features(row['state']),static=lookup[digest(row['state'])])
        if 'origin' not in row:
            records=groups[row['id']]
            assert mc==target(records,4)
            if row['split']=='train':assert mc==original[row['id']]
            row['held']=average([x['wld'] for x in records[4:]])
            row['z8']=target(records,8)
            row['lengths']=[x['plies'] for x in records]
            row['unique']=len({x['trajectory_hash'] for x in records})
    write_rows(DATA/'R.jsonl',roots)
    write_rows(DATA/'W.jsonl',wide)
    _write(DATA/'families.json',sorted(fams['train']))
    metrics={}
    for split in ('train','dev'):
        rows=[r for r in roots if r['split']==split]
        for n in NS:
            for beta in (0,.25,.5,1):
                errors=[]
                for row in rows:
                    p=mix(row['mc'],row['td'][str(n)],beta)
                    errors.append(sum((x-y)**2 for x,y in zip(p,row['held'])))
                metrics[f'{split}-{n}-{beta}']=mean(errors)
    _write(T/'result.json',dict(mse=metrics,wide=len(wide),dev=len(dev),hold=len(hold),groups=len(pool)))

if __name__=='__main__':
    from .data.supervision_study import committed_config
    from .c9_diagnosis import CONFIG
    import time
    committed_config(ROOT,CONFIG)
    assert time.time()<read(BASE/'run.json')['deadline']
    build()
    print('targets verified',flush=True)
