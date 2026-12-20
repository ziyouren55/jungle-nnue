"""Frozen single-pass Adam continuation, export and independent checks."""
import csv
import gc
import os
import random
import time
import numpy as np
import torch
from ..engine.context import observation
from ..engine.native_terra import export_model as export_native
from ..engine.native_accumulator import NativeAccumulator
from ..pikafish_transfer.relation_model import RelationNetwork, batch, export_model
from ..pikafish_transfer.relation_inference import RelationCPU
from ..value_training import weight_hash
from . import control as ctl
from .control import ROOT,OUT,CFG,sha,write,read,require
from .jobs import engine,native_spec
from .logic import fingerprint, order, Position, Move, opening, adjudicate, play, legal_moves
from .cases import fixtures

SPEC=dict(mode='terrain',hidden=512,mirror=True)
OPT=dict(lr=.00005,betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False


def baseline():
    p=ROOT/native_spec()['models']['H0']['source']['path']
    doc=read(p)
    state=torch.load(p.parent/'checkpoint.pt',map_location='cpu',weights_only=True)['development_selection']['best']
    model=RelationNetwork(SPEC,seed=1729)
    model.load_state_dict(state['model'])
    require(doc['classes']==['win','loss','draw'] and state['step']==18432 and
            weight_hash(model)==doc['provenance']['weights_sha256'],'H0 checkpoint')
    require(all(torch.equal(v,torch.tensor(doc['weights'][k],dtype=v.dtype)) for k,v in model.state_dict().items()),'portable H0')
    return model.to(DEVICE)


def start(base,seed):
    torch.manual_seed(seed)
    m=RelationNetwork(SPEC,seed=seed).to(DEVICE)
    m.load_state_dict(base.state_dict())
    return m,torch.optim.Adam(m.parameters(),**OPT)


def tensors(rows):
    args=batch([observation(Position.from_dict(r['state'])) for r in rows],SPEC)
    return tuple(x.to(DEVICE) for x in args)+(torch.tensor([r['q'] for r in rows],device=DEVICE,dtype=torch.float32),
                                            torch.tensor([r['z'] for r in rows],device=DEVICE,dtype=torch.float32))


def update(m,opt,data,ids,lam):
    args=[x[ids] for x in data]
    opt.zero_grad(set_to_none=True)
    prob=m(*args[:3]).softmax(1)
    target=(lam*args[3]+(1-lam)*args[4]).detach()
    loss=(prob[:,0]+.5*prob[:,2]-target).abs().pow(2.5).mean()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True)
    require(torch.isfinite(loss).item(),'loss')
    opt.step()
    return loss.item(),norm.item(),float(args[3].mean()),float(args[4].mean())


@torch.inference_mode()
def predict(m,data):
    return torch.cat([m(*(x[j:j+64] for x in data[:3])).softmax(1) for j in range(0,len(data[0]),64)]).cpu().numpy()


@torch.inference_mode()
def dev_metrics(m,data,rows):
    pred=predict(m,data)
    q,z=[a.cpu().numpy() for a in data[3:]]
    target=np.eye(3)[np.where(z==1,0,np.where(z==0,1,2))]
    result={}
    for name,condition in [('all',lambda r:True),('quiet',lambda r:r['quiet']),('tactical',lambda r:not r['quiet']),
                           ('near',lambda r:r['attack'] or r['defense'])]:
        idx=[i for i,r in enumerate(rows) if condition(r)]
        if not idx:
            result[name]={'n':0}
            continue
        p=pred[idx]
        score=p[:,0]+.5*p[:,2]
        y=target[idx]
        result[name]=dict(n=len(idx),mse_q=float(np.mean((score-q[idx])**2)),mse_z=float(np.mean((score-z[idx])**2)),
                          brier=float(((p-y)**2).sum(1).mean()),true=y.mean(0).tolist(),prob=p.mean(0).tolist(),
                          predicted=np.bincount(p.argmax(1),minlength=3).tolist(),draw_error=float((p[:,2]-y[:,2]).mean()))
    return result


def save(folder,key,m,opt,step,trace,diagnostics,examples):
    require(all(torch.isfinite(p).all() for p in m.parameters()),'nonfinite weights')
    p=folder/f'step-{step:04}.pt'
    tmp=p.with_suffix('.tmp')
    torch.save(dict(key=key,step=step,model=m.state_dict(),optimizer=opt.state_dict(),trace=trace,
                    cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if DEVICE=='cuda' else None,
                    rng=random.getstate(),metrics=diagnostics,examples=examples),tmp)
    tmp.replace(p)
    write(p.with_suffix('.json'),dict(sha256=sha(p),key=key,step=step))
    return p


def restore(p,key,m,opt):
    meta=read(p.with_suffix('.json'))
    require(meta['key']==key and sha(p)==meta['sha256'],'checkpoint binding')
    x=torch.load(p,map_location='cpu',weights_only=True)
    require(x['key']==key and x['step']==meta['step'],'cursor')
    m.load_state_dict(x['model'])
    opt.load_state_dict(x['optimizer'])
    torch.set_rng_state(x['cpu'])
    if DEVICE=='cuda':
        torch.cuda.set_rng_state(x['gpu'])
    random.setstate(x['rng'])
    return x


def export(folder,m,rows,source_info):
    p=folder/'portable.json'
    tmp=folder/'portable.tmp'
    if tmp.exists():
        tmp.unlink()
    export_model(tmp,m,source_info)
    tmp.replace(p)
    source=sha(p)
    artifact=export_native(p,folder/'native',source)
    def ref(path):
        return dict(path=str(path.relative_to(ROOT)),sha256=sha(path))
    spec=native_spec()
    spec['models']['new']=dict(source=ref(p),artifact=ref(artifact))
    ev=engine(spec,'new')
    portable=RelationCPU.load(p)
    cases=[(Position.from_dict(r['state']),None) for r in rows[:256]]
    cases.extend((g.positions[0],g.moves[0]) for _,g in fixtures())
    require(len(cases)>=262,'export probes')
    pred=predict(m,tensors([dict(state=s.to_dict(),q=0,z=0) for s,_ in cases]))
    errors=[0.,0.,0.]
    moves=[]
    for i,(s,mv) in enumerate(cases):
        out=np.array(ev.evaluator.probabilities(s))
        py=np.array(portable.predict(observation(s)))
        errors[0]=max(errors[0],float(abs(pred[i]-py).max()))
        errors[1]=max(errors[1],float(abs(out-py).max()))
        acc=NativeAccumulator(ev.evaluator,s)
        try:
            after=play(s,mv or legal_moves(s)[0])
            acc.push(after)
            if not adjudicate(after):
                errors[2]=max(errors[2],float(abs(np.array(acc.trace()['probabilities'])-ev.evaluator.probabilities(after)).max()))
            acc.pop()
            errors[2]=max(errors[2],float(abs(np.array(acc.trace()['probabilities'])-out).max()))
        finally:
            acc.close()
        if i<128:
            moves.append(ev.search(s,max_nodes=3072).move.to_list())
    for name,g in fixtures():
        if name=='return':
            acc=NativeAccumulator(ev.evaluator,g.positions[0])
            for s in g.positions[1:5]:
                acc.push(s)
                errors[2]=max(errors[2],float(abs(np.array(acc.trace()['probabilities'])-ev.evaluator.probabilities(s)).max()))
            for _ in range(4):
                s=acc.pop()
                errors[2]=max(errors[2],float(abs(np.array(acc.trace()['probabilities'])-ev.evaluator.probabilities(s)).max()))
            acc.close()
    require(errors[0]<1e-5 and max(errors[1:])<1e-12,('export',errors))
    return dict(ref=spec['models']['new'],errors=errors,probes=len(cases),moves=moves,
                hashes={q.name:sha(q) for q in artifact.parent.iterdir() if q.is_file()})


def smoke():
    folder=OUT/'smoke'
    folder.mkdir(exist_ok=True)
    t=time.monotonic()
    base=baseline()
    rows=[dict(state=opening(90010000+i).position.to_dict(),q=(i%9)/8,z=(i%3)*.5) for i in range(256)]
    data=tensors(rows)
    m,opt=start(base,2321)
    ids=order(32,2321)
    key=fingerprint(ids)
    update(m,opt,data,ids[:16],.5)
    cp=save(folder,key,m,opt,1,[],{},[])
    t1=time.monotonic()
    expected=update(m,opt,data,ids[16:],.5),weight_hash(m),predict(m,data)
    prev=opt.state_dict()
    m,opt=start(base,2321)
    restore(cp,key,m,opt)
    require(update(m,opt,data,ids[16:],.5)==expected[0] and weight_hash(m)==expected[1]
            and np.array_equal(predict(m,data),expected[2]),'resume')
    current=opt.state_dict()
    require(prev['param_groups']==current['param_groups'] and all(torch.equal(v,current['state'][i][k])
            for i,d in prev['state'].items() for k,v in d.items()),'Adam resume')
    t2=time.monotonic()
    for _ in range(8):
        update(m,opt,data,ids[:16],.5)
    t3=time.monotonic()
    result=export(folder,m,rows,dict(test=True))
    return dict(device=DEVICE,torch=str(torch.__version__),adam=OPT,check='step 2 identical Adam, predictions and weights',
                errors=result['errors'],u=(t3-t2)/8,f=t1-t+time.monotonic()-t3,probe=t2-t1)


def train(freeze,lock,groups=(('R3','R4'),('R1','R2')),parent=None,indexer=None):
    from .jobs import get
    base=baseline()
    require(DEVICE==freeze['training']['device'],'training device changed')
    orig=weight_hash(base)
    ref_norm=sum(float(p.detach().square().sum()) for p in base.parameters())**.5
    dev=get(OUT/'dev.gz')
    dev_data=tensors(dev)
    h0=engine(native_spec(),'H0')
    h_moves=[h0.search(Position.from_dict(r['state']),max_nodes=3072).move.to_list() for r in dev[:128]]
    write(OUT/'dev-H0.json',dict(metrics=dev_metrics(base,dev_data,dev),moves=h_moves))
    specs=native_spec()
    for group in groups:
        for seed in CFG['seeds']:
            if parent:
                parent(base,seed)
                orig=weight_hash(base)
                ref_norm=sum(float(p.detach().square().sum()) for p in base.parameters())**.5
            for arm in group:
                ctl.check()
                label=f'{arm}-{seed}'
                folder=OUT/'fit'/label
                folder.mkdir(parents=True,exist_ok=True)
                index=indexer(arm,seed) if indexer else 'quiet_preferred' if arm=='R4' else 'all'
                rows=get(OUT/(index+'.gz'))
                n=len(rows)//16
                require(n==freeze['profile']['train'],'size')
                ids=order(len(rows),seed)
                params=dict(arm=arm,seed=seed,index=lock[index],dev=lock['dev'],shuffle=fingerprint(ids),
                    freeze=sha(OUT/'freeze.json'),adam=OPT,steps=n,initial=orig,device=DEVICE,precision='fp32',
                    batch=16,lam=CFG['lambda'][arm],power=2.5,clip='activation only, no gradient or parameter clipping')
                key=fingerprint(params)
                done=folder/'result.json'
                if not done.exists():
                    write(folder/'config.json',params)
                    m,opt=start(base,seed)
                    data=tensors(rows)
                    saved=sorted(folder.glob('step-*.json'))
                    state=restore(saved[-1].with_suffix('.pt'),key,m,opt) if saved else dict(step=0,trace=[],metrics={},examples=[])
                    trace,metrics,examples=state['trace'],state['metrics'],state['examples']
                    if CFG.get('id')=='C26-v1' and not state['step']:
                        metrics['0']=dev_metrics(m,dev_data,dev)
                    window=[]
                    start_time=time.monotonic()
                    for i in range(state['step'],n):
                        idx=ids[i*16:i*16+16]
                        if i==0:
                            with torch.no_grad():
                                predictions=m(*(x[idx] for x in data[:3])).softmax(1)
                                for j,prob in zip(idx,predictions.tolist()):
                                    examples.append(dict(id=rows[j]['id'],q=rows[j]['q'],z=rows[j]['z'],wld=prob))
                        vals=update(m,opt,data,idx,params['lam'])
                        if i==0:
                            examples[0]['batch_loss']=vals[0]
                        window.append(vals)
                        step=i+1
                        if step%16==0:
                            drift=sum(float((p.detach()-q.detach()).square().sum()) for p,q in zip(m.parameters(),base.parameters()))**.5/ref_norm
                            trace.append([step,*np.mean(window,0).tolist(),drift,time.monotonic()-start_time])
                            window=[]
                            write(folder/'curve.csv','step,loss,gradient_norm,q,z,relative_drift,seconds\n'+
                                  ''.join(','.join(map(str,row))+'\n' for row in trace))
                        if step%(n//4)==0:
                            metrics[str(step)]=dev_metrics(m,dev_data,dev)
                        if step%64==0 or step==n:
                            p=save(folder,key,m,opt,step,trace,metrics,examples)
                            ctl.tick(f'{label} 已更新 {step}/{n}',p,pending_job=label)
                        if ctl.STOP.exists() or ctl.elapsed()>=41400:
                            ctl.check()
                    require(weight_hash(m)!=orig and trace[-1][5]>0,'zero change')
                    out=export(folder,m,dev,dict(arm=label,step=n,weights_sha256=weight_hash(m),binding=key))
                    out.update(key=key,metrics=metrics,examples=examples,first_loss=examples[0]['batch_loss'],
                               changed=sum(a!=b for a,b in zip(out['moves'],h_moves)),weights=weight_hash(m))
                    write(done,out)
                    del data,m,opt
                    gc.collect()
                result=read(done)
                require(result['key']==key and all(sha(ROOT/v['path'])==v['sha256'] for v in result['ref'].values()),'model binding')
                if CFG.get('id')=='C26-v1':
                    ref=CFG['sources'][str(seed)]
                    require(arm!='A' or result['weights']==ref['A_weights'],'A did not reproduce')
                    require(orig==ref['initial'] and lock[index]==ref['index'] and
                            params['shuffle']==ref['shuffle'],'C26 training binding')
                specs['models'][label]=result['ref']
                ctl.s['complete']['exports']=len(specs['models'])-1
                ctl.tick('核验末点并继续冻结顺序',done)
    write(OUT/'models.json',specs)
    return specs
