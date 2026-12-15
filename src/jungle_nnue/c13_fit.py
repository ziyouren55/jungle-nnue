"""Deterministic CUDA updates with atomically published optimizer state."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import math
import signal
import torch
from .c13_pipeline import (ROOT,BASE,SOURCE,D,T,TEST,CFG,STOP,NAMES,read,read_jsonl,guard,progress,
                           immutable,_binding,_write,bound,rows,random)
from .c11_prepare import RelationNetwork,weight_hash,record,tensors,MODEL_SPEC
from .c3_training import losses,verified_export
from .pikafish_transfer.relation_model import batch

SPEC={**MODEL_SPEC,'hidden':512}


def model_from(ref):
    item=read(_binding(ROOT,ref))
    assert item['spec']==SPEC
    model=RelationNetwork(SPEC,seed=1733)
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in item['weights'].items()})
    assert weight_hash(model)==item['provenance']['weights_sha256']
    return model


def score_all(model,dev):
    data={}
    for k,(xs,y,w) in dev.items():
        res={}
        with torch.inference_mode():
            out=torch.cat([model(*(v[i:i+128] for v in xs)).softmax(1) for i in range(0,len(y),128)])
            assert torch.isfinite(out).all() and torch.allclose(out.sum(1),torch.ones_like(y[:,0]))
            res.update(ce=float(-(y*out.clamp_min(1e-30).log()).sum(1).mean()),
                       brier=float((out-y).square().sum(1).mean()),mean_wld=out.mean(0).tolist(),
                       target=y.mean(0).tolist())
            res['q_mae']=float(((out[:,0]-out[:,1])-(y[:,0]-y[:,1])).abs().mean())
        data[k]=res
    return data


def cuda(ds):
    x,y,w=tensors(ds,SPEC)
    return tuple(t.cuda() for t in x),y.cuda(),w.cuda()


def fit(stage,name,ref,training,order,dev,identity,fault=False):
    folder=T/stage/name
    folder.mkdir(exist_ok=True,parents=True)
    identity=dict(**identity,source=ref,torch=str(torch.__version__),device=torch.cuda.get_device_name(0))
    immutable(folder/'config.json',identity)
    result=folder/'result.json'
    if result.exists():
        saved=read(result)
        _binding(ROOT,saved['portable'])
        _binding(ROOT,saved['checkpoint'])
        return saved
    torch.manual_seed(identity['seed'])
    model=model_from(ref).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=CFG['lr'],foreach=False)
    x,y,_=training
    steps=len(order)//64
    first=0
    curve=[]
    trace=[]
    files=sorted(folder.glob('step-*.pt'))
    if files:
        state=torch.load(files[-1],map_location='cpu',weights_only=True)
        assert state['identity']==identity
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        torch.random.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda'])
        first,curve,trace=state['step'],state['curve'],state['trace']
        assert first==len(trace)
    print(stage,name,'from',first,'of',steps,flush=True)
    idx=torch.tensor(order,device='cuda').reshape(steps,64)
    if not first:
        curve.append(dict(step=0,scores=score_all(model,dev)))
    for i in range(first,steps):
        opt.zero_grad(set_to_none=True)
        sel=idx[i]
        logits=model(*(v[sel] for v in x))
        labels=y[sel]
        if stage=='fitC':
            a=identity['teacher_weight']
            loss=a*losses(logits[:48],labels[:48])[0]+(1-a)*losses(logits[48:],labels[48:])[0]
        else:
            loss=losses(logits,labels)[0]
        value=loss.item()
        assert math.isfinite(value)
        loss.backward()
        opt.step()
        trace.append(value)
        step=i+1
        if step in (steps//4,steps//2,steps):
            curve.append(dict(step=step,scores=score_all(model,dev)))
        if step%32==0 or step==steps or STOP.exists():
            progress(model=name,step=step,total=steps)
            checkpoint=folder/f'step-{step:06d}.pt'
            temp=checkpoint.with_suffix('.part')
            torch.save(dict(identity=identity,model=model.state_dict(),opt=opt.state_dict(),
                            step=step,rng=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                            trace=trace,curve=curve),temp)
            temp.replace(checkpoint)
            guard()
        if fault and step==37:
            print('rehearsal SIGKILL at step 37',flush=True)
            os.kill(os.getpid(),signal.SIGKILL)
    model.cpu()
    h=weight_hash(model)
    probe=sample_dev()
    path=folder/'portable.json'
    error=verified_export(path,model,dict(weights_sha256=h,**identity),batch(probe,SPEC),probe)
    data=dict(weights=h,trace=trace,curve=curve,error=error,portable=bound(ROOT,path),
              checkpoint=bound(ROOT,folder/f'step-{steps:06d}.pt'))
    _write(result,data)
    return data


def sample_dev():
    return [record(r,r['z']) for r in rows('dev')[:32]]


def exercise(stage,players):
    samples=[record(r,r['mc']) for r in rows('G8192')[:256]]
    training=cuda(samples)
    dev={'small':cuda(sample_dev())}
    order=list(range(256))*16
    params=dict(seed=1733,mode='test-only')
    if stage=='testA':
        path=T/stage/'restart'
        stopped=any(path.glob('step-*.pt'))
        value=fit(stage,'restart',players['H0'],training,order,dev,params,not stopped)
        return dict(hash=value['weights'])
    other=fit(stage,'continuous',players['H0'],training,order,dev,params)
    first=read(T/'testA/restart/result.json')
    assert all(other[key]==first[key] for key in ('weights','trace','curve'))
    return dict(equal=True,weights=other['weights'])


def execute(stage,players):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if TEST:
        return exercise(stage,players)
    split=read(SOURCE/'split.done.json')
    trial=stage=='trial'
    tag='A' if trial else stage[-1]
    seed=CFG['training'][tag]
    names=NAMES[:1 if trial else 4 if tag=='A' else 2]
    dev={}
    for key in ('legacy','fresh'):
        ds=list(read_jsonl(_binding(ROOT,split['files'][key])))
        dev[key]=cuda(ds)
        if key=='legacy':
            dev['legacy_clean']=cuda([r for r in ds if r['episode_id']!='7118418'])
        for quiet in (True,False):
            sub=[r for r in ds if (r['stratum']=='quiet')==quiet]
            if sub:
                dev[key+('_quiet' if quiet else '_tactical')]=cuda(sub)
    dev['autonomous']=cuda([record(r,r['z']) for r in rows('dev')])
    result={name:players[name] for name in names}
    if stage=='fitC':
        result['M1-N']=read(SOURCE/'fitB.done.json')['roster']['M1-N']
        ref=split['files']['N']
        teacher=list(read_jsonl(_binding(ROOT,ref)))
        roots=rows('G8192')
        assert len(teacher)==65536 and len(roots)==8192
        rng=random.Random(seed)
        rng.shuffle(teacher)
        rng.shuffle(roots)
        teacher=teacher[:512*48]
        ds=[]
        for i in range(512):
            ds.extend(teacher[i*48:i*48+48])
            ds.extend(record(r,r['mc']) for r in roots[i*16:i*16+16])
        schedule=T/'fitC-order.json'
        immutable(schedule,dict(teacher=[r['id'] for r in teacher],mc=[r['id'] for r in roots]))
        training=cuda(ds)
        for name,a in CFG['mix'].items():
            guard()
            identity=dict(seed=seed,lr=CFG['lr'],sampler=bound(ROOT,schedule),pool=ref,teacher_weight=a)
            result[name]=fit(stage,name,players['M1'],training,list(range(len(ds))),dev,identity)['portable']
        return dict(roster=result)
    for pool in ('O','N'):
        guard()
        progress(pool=pool,action='prepare tensors')
        ref=split['files'][pool]
        ds=list(read_jsonl(_binding(ROOT,ref)))
        if trial:
            ds=ds[:2048]
        assert len(ds)%64==0
        order=list(range(len(ds)))
        random.Random(seed).shuffle(order)
        schedule=T/(stage+'-'+pool+'.json')
        immutable(schedule,[ds[i]['id'] for i in order])
        training=cuda(ds)
        for name in names:
            guard()
            key=name+'-'+pool
            result[key]=fit(stage,key,players[name],training,order,dev,
                            dict(seed=seed,lr=CFG['lr'],sampler=bound(ROOT,schedule),pool=ref))['portable']
        del ds,training
    return dict(roster=result)
