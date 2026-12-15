"""Preserve sampling and optimizer controls while changing only the C6 target."""
from functools import partial
import math
import subprocess
from statistics import median, quantiles
import time

import torch
from torch.nn import functional as F

from .c3_rollouts import MODEL_SPEC, bound, read
from .c3_training import batches, losses, read_jsonl, rl_rows, starting_weights, supervised_rows
from .c4_training import gradients, hash_plan, one_arm
from .c6_labels import root_id
from .data.c5_experience import batch_stream
from .pikafish_transfer.relation_model import RelationNetwork, tensors
from .restart_matches import _binding, _write

STEPS = (0, 32, 64, 128, 256)
GRADIENT_STEPS = (1, 32, 64, 128, 256)
LEGACY_WLD = {'W':12330,'L':10612,'D':9826}


def q_columns(rows, labels):
    columns = {budget:[] for budget in ('768','6144')}
    for row in rows:
        item=labels[root_id(row)]
        if item['z']!=row['target_wld'] or item['family']!=row['board_family'] or item['state']!=row['position']:
            raise ValueError('C6 labelled root does not match frozen row')
        for budget, bucket in columns.items():
            q=item['search'][budget]['q']
            if not math.isfinite(q) or not -1<=q<=1:
                raise ValueError('C6 target outside W-minus-L range')
            bucket.append(q)
    return {key:torch.tensor(values,dtype=torch.float32) for key,values in columns.items()}


def calibrate(seed, initial, spec, roots, q, teacher, plan, anchor):
    model=RelationNetwork(spec,seed=seed)
    model.load_state_dict(initial,strict=True)
    params=tuple(model.parameters())
    out_params=tuple(model.fc2.parameters())
    train_x,z,_=roots
    old_x,t,_=teacher
    audits=[]
    ratios=[]
    for index in range(0,len(plan),len(plan)//16):
        ids=plan[index];old=anchor[index]
        logits=model(*(x[ids] for x in train_x))
        term,low=losses(logits,z[ids],q['768'][ids])
        _,high=losses(logits,z[ids],q['6144'][ids])
        teach,_=losses(model(*(x[old] for x in old_x)),t[old])
        terms={'R':term,'S768':low,'S6144':high,'A':teach}
        weights={name:1.0 for name in terms}
        all_parts=gradients(terms,weights,params)
        output=gradients(terms,weights,out_params)
        r,s=all_parts['R']['unweighted'],all_parts['S6144']['unweighted']
        if s>0:
            ratios.append(r/s)
        audits.append({'batch':index,'global':all_parts,'output':output})
    if not ratios:
        raise ValueError('C6 probe found no finite nonzero deep search gradient')
    ratio=median(ratios)
    beta=min(0.99,(0.5*ratio)/(1+0.5*ratio))
    measured = [beta / (1-beta) * item['global']['S6144']['unweighted'] / item['global']['R']['unweighted']
                for item in audits if item['global']['R']['unweighted'] > 0]
    if not measured:
        raise ValueError('C6 probe found no nonzero terminal gradient')
    return {'batches':audits,'beta':beta,'median_unweighted_r_over_q':ratio,
            'weighted_ratio_median':median(measured),'weighted_ratio_deciles':quantiles(measured,n=10)}


def dev_diagnostics(model, dev_probe, qdev, initial):
    x = dev_probe[0]
    with torch.inference_mode():
        logits=torch.cat([model(*(piece[i:i+128] for piece in x)) for i in range(0,len(qdev['768']),128)])
        distribution=F.softmax(logits,dim=1)
        output=distribution[:,0]-distribution[:,1]
        metrics={key:{'mse':float(F.mse_loss(output,truth)),
                      'mae':float((output-truth).abs().mean()),
                      'sign_match':float((output.sign()==truth.sign()).float().mean())}
                 for key,truth in qdev.items()}
        params=model.state_dict()
        size=math.sqrt(sum(float(w.square().sum()) for w in initial.values()))
        movement=math.sqrt(sum(float((params[key]-old).square().sum()) for key,old in initial.items()))/size
    return {'root_utility':metrics,'relative_parameter_drift':movement}


def train(root, base, cfg, run, config, *, names=None, seed=None, provided_labels=None,
          reuse_d10_indices=False, beta_override=None):
    start=time.time()
    planned=cfg['labels']['steps']
    if planned not in (256,512):
        raise ValueError('C6 requires frozen 256- or 512-step treatments')
    seed = cfg['seed'] if seed is None else seed
    checkpoints = STEPS if planned == 256 else (*STEPS,512)
    gradient_steps = GRADIENT_STEPS if planned == 256 else (*GRADIENT_STEPS,512)
    out=base/'training'
    out.mkdir(exist_ok=True)
    labels_ref=provided_labels or bound(root,base/'labels/full/result.json')
    labelled=read(_binding(root,labels_ref))
    if not labelled['passed']:
        raise ValueError('C6 needs both shallow and deep labels')
    source=read(_binding(root,labelled['dataset']))
    labelled_rows={r['id']:r for r in read_jsonl(_binding(root,labelled['rows']))}
    training, dev_probe=(rl_rows(root,source['sets'][name]) for name in ('train','dev'))
    if len(labelled_rows)!=len(training)+len(dev_probe):
        raise ValueError('C6 mismatched paired root population')
    parent=read(_binding(root,cfg['parent']))
    c5=read(_binding(root,cfg['c5_training']))
    c5_sampler=read(_binding(root,c5['sampler']))
    c5_dataset=read(_binding(root,cfg['c5_dataset']))
    c5cfg=read(_binding(root,cfg['c5_config']))
    c4=read(_binding(root,c5cfg['c4_config']))
    previous=read(_binding(root,c4['legacy_run']))
    if c5['players']['H0']!=parent['model'] or not c5['passed']:
        raise ValueError('C6 H0 ancestry differs')
    dev=rl_rows(root,c5_dataset['dev'])
    teacher, teacher_dev, ids=supervised_rows(root,parent)
    if ids!=previous['supervised_row_ids']:
        raise ValueError('C6 historical teacher subpool changed')
    recipe=parent['training']
    frozen_anchor=batches(teacher,{**recipe,'domain_batch':recipe['anchor_batch']},seed+1,True)
    if seed==cfg['seed'] and hash_plan(frozen_anchor)!=c5_sampler['anchor_sha256']:
        raise ValueError('C6 anchor definition differs from C5')
    anchor=frozen_anchor[:planned]
    control=batches(teacher,{**recipe,'steps':planned,'domain_batch':{'brainking':60,'npz_restart':20}},
                    seed+1,True)
    if reuse_d10_indices:
        if source['sets']['train'] != c5_dataset['sets']['D10'] or seed != cfg['seed'] or planned != 512:
            raise ValueError('C6 can reuse the historical D10 stream only for a matched R5K run')
        indices=c5_sampler['indices']['D10']
        exposure=c5_sampler['exposure']['D10']
    else:
        indices, exposure=batch_stream(training,LEGACY_WLD,planned,64,seed)
    if exposure['max_exposure']>cfg['labels']['max_exposure'] or exposure['covered_roots']!=len(training):
        raise ValueError('C6 paired root plan exceeds predeclared root caps')
    plan=torch.tensor(indices,dtype=torch.long)
    if reuse_d10_indices and hash_plan(plan)!=c5_sampler['hashes']['D10']:
        raise ValueError('C6 original D10 sampler hash differs')
    _write(out/'sampler.json',{'indices':indices,'anchor':anchor.tolist(),'supervised':control.tolist(),
                               'root_ids':[root_id(r) for r in training],'teacher_row_ids':[r['id'] for r in teacher],
                               'hashes':{k:hash_plan(v) for k,v in {'rl':plan,'anchor':anchor,'supervised':control}.items()},
                               'exposure':exposure})
    torch.set_num_threads(recipe['torch_threads'])
    torch.use_deterministic_algorithms(True)
    init, init_sha=starting_weights(root,parent)
    spec={**MODEL_SPEC,'hidden':512}
    all_training=tensors(training,spec)
    old=tensors(teacher,spec)
    value_targets=q_columns(training,labelled_rows)
    calibration=calibrate(seed,init,spec,all_training,value_targets,old,plan,anchor)
    if beta_override is not None:
        calibration['beta_calibrated_before_override']=calibration['beta']
        calibration['beta']=beta_override
    _write(out/'gradient-probe.json',calibration)
    qdev=q_columns(dev_probe,labelled_rows)
    diagnostic=partial(dev_diagnostics,dev_probe=tensors(dev_probe,spec),qdev=qdev,initial=init)
    held=tensors(dev,spec)
    held_q=torch.tensor([row['root_q'] for row in dev])
    old_held=tensors(teacher_dev,spec)
    old_groups=[row['group_id'] for row in teacher_dev]
    binding={'config':bound(root,config),'git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
             'labels':labels_ref,'sampler':bound(root,out/'sampler.json'),'gradient_probe':bound(root,out/'gradient-probe.json'),
             'initial_weights_sha256':init_sha,'torch':str(torch.__version__),'seed':seed}
    groups={'T0':('768',0.),'T1':('768',.5),'T2':('6144',.5),'T3':('768',1.),
            'T4':('6144',1.),'T5':('6144',calibration['beta']),'S-80-C6':('768',0.)}
    players={'H0':parent['model'],'D10-512':c5['players']['D10']}
    results={}
    deadline=min(run['deadline']-900,start+3600)
    for name in groups if names is None else names:
        budget,weight=groups[name]
        arm_cfg={**parent,'seed':seed,'training':{**recipe,'lambda':weight}}
        pure=name=='S-80-C6'
        arm_data=(all_training,value_targets[budget],old,held,held_q,old_held,old_groups,dev[:32])
        sampler={name:plan,'anchor':anchor,'S-80':control}
        receipt=one_arm(root,out/name,name,arm_cfg,{**binding,'condition':name,'q_budget':None if pure else budget,
                        'search_weight':weight,'teacher_anchor':1.0 if pure else .15},init,arm_data,sampler,deadline,
                        recipe=('teacher',1.0) if pure else (name,.15),checkpoints=checkpoints,
                        gradient_steps=gradient_steps,extra_dev=diagnostic,output_gradients=True)
        players[name]=receipt['model']
        results[name]={'result':bound(root,out/name/'result.json'),'model':receipt['model'],
                       'last':receipt['curve'][-1],'search_weight':weight,'q_budget':None if pure else budget,
                       'portable_error':receipt['portable_max_error'],'checkpoints':receipt['checkpoints']}
    report={'passed':True,'players':players,'arms':results,'binding':binding,
            'search_beta':calibration['beta'],'seconds_this_attempt':time.time()-start}
    _write(out/'result.json',report)
    return report
