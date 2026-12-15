"""Matched C10 training with shared anchors and no-replacement epoch sampling."""
from collections import Counter, defaultdict
import math
import random
import subprocess
import time

import torch

from .c3_rollouts import MODEL_SPEC, bound, read, write_rows
from .c3_training import batches, gradient_norm, losses, read_jsonl, starting_weights, supervised_rows, verified_export
from .c4_training import gradients, save_checkpoint, scores
from .engine.context import observation
from .engine.rules import Position
from .pikafish_transfer.relation_model import RelationNetwork, tensors
from .restart_matches import _binding, _write
from .value_training import weight_hash


from .c8_training import record
from .c9_targets import mix


def train(root, base, cfg, run, config, *, phase, arms, pools, dev, seed, goal, cap,
          batch_size=16, only=None, deadline=None, lr=2e-4, legacy=False):
    """arms[name]=(pool_name, horizon, bootstrap_share)."""
    start_time = time.time()
    out = base/'training'/phase
    out.mkdir(parents=True,exist_ok=True)
    c6 = read(_binding(root,cfg['c6_config']))
    parent = read(_binding(root,c6['parent']))
    spec = {**MODEL_SPEC,'hidden':512}
    torch.set_num_threads(parent['training']['torch_threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    init, start_sha = starting_weights(root,parent)
    steps = goal
    assert steps in (128,512,1024) and batch_size==16
    if not steps or not dev:
        raise ValueError('C10 has insufficient complete roots for a matched run')
    points = sorted({k for k in (0,16,32,64,128,256,512,steps) if k<=steps})
    teacher, old_dev, teacher_ids = supervised_rows(root,parent)
    teacher_x,teacher_y,_ = tensors(teacher,spec)
    old_data = tensors(old_dev,spec)
    teacher_dev_groups = [x['group_id'] for x in old_dev]
    settings = parent['training']
    # batch_size=8 still uses a 3:1 teacher-domain mix and the same 15% loss share.
    anchor = batches(teacher,{**settings,'steps':steps,'domain_batch':{'brainking':3,'npz_restart':1}},seed+19,True)
    total_batch = batch_size+4
    control = batches(teacher,{**settings,'steps':steps,
                     'domain_batch':{'brainking':total_batch*3//4,'npz_restart':total_batch//4}},seed+19,True)
    if not legacy:
        extra=batches(teacher,{**settings,'steps':steps,'domain_batch':{'brainking':12,'npz_restart':4}},seed+71,True)
        control=torch.cat((anchor,extra),dim=1)
        assert torch.equal(anchor,control[:,:4]) and control.shape==(steps,20)
    plans, root_exposure = {}, {}
    for name, pool in pools.items():
        rng = random.Random(seed+500)
        flat = []
        while len(flat)<steps*batch_size:
            ids = list(range(len(pool)))
            rng.shuffle(ids)
            flat.extend(ids)
        plans[name] = torch.tensor(flat[:steps*batch_size]).reshape(steps,batch_size)
        root_exposure[name] = Counter(pool[i]['id'] for i in flat[:steps*batch_size])
        if max(root_exposure[name].values())>cap:
            raise ValueError('C10 sampling exceeded root exposure cap')
    _write(out/'sampler.json',{'roots':{p:[r['id'] for r in rows] for p,rows in pools.items()},
                               'indices':{p:m.tolist() for p,m in plans.items()},'anchor':anchor.tolist(),
                               'control':control.tolist(),'teacher_row_ids':[r['id'] for r in teacher],
                               'source_pool_ids':teacher_ids,'exposure':root_exposure,'steps':steps,'cap':cap,
                               'batch_size':batch_size,'actual_input_forwards_per_arm':steps*total_batch})
    dev_rows = [record(r,r['z8'] if 'z8' in r else r['z']) for r in dev]
    from .c10_history import C9,DATA
    slices={'newdev':dev}
    for domain in ('C5-dev',):
        slices[domain]=list(read_jsonl(DATA/(domain+'.jsonl')))
    slices['C9-dev']=list(read_jsonl(C9/'data/W-dev.jsonl'))
    slices['C8-dev']=[r for r in read_jsonl(C9/'data/R.jsonl') if r['split']=='dev']
    measurements={}
    for domain,ds in slices.items():
        data=tensors([record(r,r['z8'] if 'z8' in r else r['z']) for r in ds],spec)
        measurements[domain]=data
    labelling = []
    true_targets = {}
    for name,(pool,n,beta) in arms.items():
        labels=[]
        for row in pools[pool]:
            q=mix(row['mc'],row['td'][str(n)],beta)
            labels.append(q)
            labelling.append(dict(arm=name,root_id=row['id'],n=n,beta=beta,q=q))
        true_targets[name]=torch.tensor(labels,dtype=torch.float32)
    write_rows(out/'labels.jsonl',labelling)
    inputs = {p:tensors([record(row,[0.,0.,1.]) for row in rows],spec)[0] for p,rows in pools.items()}
    dev_data = tensors(dev_rows,spec)
    dv = dev_data[1][:,0]-dev_data[1][:,1]
    initial_norm = math.sqrt(sum(float(x.square().sum()) for x in init.values()))
    code = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    binding = {'schema':'jungle-c10-train-v1','seed':seed,'code':code,'config':bound(root,config),
               'optimizer':'adam_reset_fp32','learning_rate':lr,'steps':steps,'start_weights_sha256':start_sha,
               'sampler':bound(root,out/'sampler.json'),'labels':bound(root,out/'labels.jsonl'),'torch':str(torch.__version__)}
    results = {}
    players = {}
    selected_arms = only or (*arms,'S-C10')
    if deadline is None:
        deadline = run['deadline']-cfg['reserve_seconds']

    for name in selected_arms:
        arm_started = time.time()
        folder = out/name
        folder.mkdir(exist_ok=True)
        identity = {**binding,'arm':name}
        model = RelationNetwork(spec,seed=seed)
        model.load_state_dict(init,strict=True)
        optimizer = torch.optim.Adam(model.parameters(),lr=lr)
        params = tuple(model.parameters())
        curve, trace, window = [], [], []
        first = 0
        receipts = sorted(folder.glob('step-*.pt'))
        if receipts:
            stored = torch.load(receipts[-1],map_location='cpu',weights_only=True)
            if stored['binding']!=identity:
                raise ValueError('C10 checkpoint identity mismatch')
            model.load_state_dict(stored['model'],strict=True)
            optimizer.load_state_dict(stored['optimizer'])
            torch.random.set_rng_state(stored['torch_rng'])
            first,curve,trace,window = stored['step'],stored['curve'],stored['gradient'],stored['window']

        def report(step):
            movement = math.sqrt(sum(float((x-init[k]).square().sum()) for k,x in model.state_dict().items()))
            row = {'step':step,'development':scores(model,dev_data,dv),
                   'teacher_development':scores(model,old_data,None,teacher_dev_groups),
                   'parameter_drift':movement/initial_norm}
            row['layer_drift']={k:float((x-init[k]).norm()) for k,x in model.state_dict().items()}
            row['elapsed']=time.time()-arm_started
            row['unique']=len(set(plans[arms[name][0]][:step].flatten().tolist())) if name in arms else 0
            row['strata']={}
            with torch.inference_mode():
                for domain,(xs,ys,_) in measurements.items():
                    p=torch.cat([model(*(x[i:i+128] for x in xs)).softmax(1) for i in range(0,len(ys),128)])
                    if not torch.isfinite(p).all():raise ValueError('nonfinite dev')
                    v=p[:,0]-p[:,1]
                    y=ys[:,0]-ys[:,1]
                    losses_by_row=torch.stack((-(p.clamp_min(1e-30).log()*ys).sum(1),(p-ys).square().sum(1),
                        (v-y).square(),(v-y).abs(),(p[:,2]>=.9).float(),(v.sign()==y.sign()).float()),dim=1)
                    bins=defaultdict(list)
                    for i,entry in enumerate(slices[domain]):
                        for key in ('all','side'+str(entry['state']['side']),'stage'+str(min(4,entry['state']['ply']//50)),
                                    str(entry.get('opponent',entry.get('policy','unknown')))):
                            bins[key].append(i)
                    row['strata'][domain]={key:dict(n=len(ix),ce_brier_mse_mae_draw90_sign=losses_by_row[ix].mean(0).tolist())
                                           for key,ix in bins.items()}
            if window:
                row['window'] = {key:sum(x[key] for x in window)/len(window) for key in window[0]}
                window.clear()
            curve.append(row)
            save_checkpoint(folder,model,optimizer,step,identity,curve,trace,window,root)
            print('C10',phase,name,step,'dev WLD CE',row['development']['ce'],flush=True)

        if not receipts:
            report(0)
        for step in range(first+1,steps+1):
            if time.time()>=deadline:
                raise TimeoutError(f'C10 train budget expired at {phase}/{name} step {step}')
            optimizer.zero_grad(set_to_none=True)
            old_index = (anchor if name in arms else control)[step-1]
            teacher_ce = losses(model(*(x[old_index] for x in teacher_x)),teacher_y[old_index])[0]
            parts = {'teacher_ce':teacher_ce}
            weights = {'teacher_ce':1.}
            if name in arms:
                pool = arms[name][0]
                i = plans[pool][step-1]
                parts['mc_ce'] = losses(model(*(x[i] for x in inputs[pool])),true_targets[name][i])[0]
                weights = {'teacher_ce':.15,'mc_ce':.85}
            total = sum(parts[k]*weight for k,weight in weights.items())
            if step in (1,*points):
                before = [p.detach().clone() for p in params]
                measured = gradients(parts,weights,params)
            total.backward()
            norm = gradient_norm(params)
            if not math.isfinite(norm):
                raise ValueError('C10 nonfinite gradient')
            optimizer.step()
            if step in (1,*points):
                update = math.sqrt(sum(float((after.detach()-old).square().sum()) for after,old in zip(params,before)))
                trace.append({'step':step,'components':measured,'gradient_norm':norm,'update_norm':update})
            window.append({'total_loss':float(total.detach()),**{k:float(v.detach()) for k,v in parts.items()}})
            if step in points:
                report(step)
        exports = {}
        hashes = {}
        errors = {}
        for point in points:
            path = folder/f'step-{point:06d}.pt'
            saved = torch.load(path,map_location='cpu',weights_only=True)
            model.load_state_dict(saved['model'],strict=True)
            h = weight_hash(model)
            filename = folder/f'model-{point}.json'
            errors[str(point)] = verified_export(filename,model,{**identity,'steps':point,'weights_sha256':h,
                                                                 'source_checkpoint':bound(root,path)},
                                                 dev_data[0],dev_rows[:32])
            exports[str(point)] = bound(root,filename)
            hashes[str(point)] = h
            if point in (64,128,256,512,1024):players[f'{name}-{point}'] = exports[str(point)]
        result = {'binding':identity,'curve':curve,'gradients':trace,'exports':exports,'weights_sha256':hashes,
                  'portable_max_error':errors,'checkpoints':[bound(root,folder/f'step-{i:06d}.pt') for i in points],
                  'wall_seconds':time.time()-arm_started}
        _write(folder/'result.json',result)
        results[name] = bound(root,folder/'result.json')
    output = {'passed':True,'arms':results,'players':players,'binding':binding,
              'wall_seconds':time.time()-start_time}
    _write(out/'result.json',output)
    return output
