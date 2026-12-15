"""Run only the predeclared C6 follow-up supported by verified primary results."""
from itertools import islice
import time

from .c3_rollouts import bound, read
from .c3_training import read_jsonl
from .c6_evaluation import compare, export_checkpoints
from .c6_labels import generate
from .c6_pipeline import SUPERVISED, confirm, screen_candidates, wait_receipt
from .c6_training import train
from .restart_matches import _binding, _write


def history_refs(root,base):
    return [bound(root,base/'evaluation'/phase/'result.json') for phase in ('early','screen','selection','confirm')
            if (base/'evaluation'/phase/'result.json').is_file()]


def expansion_recipe(root,base,screen):
    contrast=(('T2','T1'),('T4','T3'))
    tactics=read(base/'tactics/supplement/result.json')
    eligible=[(deep,shallow) for deep,shallow in contrast
              if screen['comparisons'][f'{deep}-{shallow}']['difference']>=.05
              and screen['tactical_guards'][deep]['passed']
              and tactics['regressions_against_h0_960'][deep]==0]
    if not eligible:
        return None
    return max(eligible,key=lambda names:screen['comparisons'][f'{names[0]}-{names[1]}']['difference'])


def one_expansion(root,base,cfg,run,config,deep,shallow,previous):
    child=base/'expansion'
    child.mkdir(exist_ok=True)
    data=child/'data'
    data.mkdir(exist_ok=True)
    original=read(base/'data/dataset.json')
    source=read(_binding(root,cfg['c5_dataset']))
    dataset={**original,'sets':{**original['sets'],'train':source['sets']['D10']}}
    _write(data/'dataset.json',dataset)
    _write(child/'choice.json',{'deep':deep,'shallow':shallow,
                               'source':bound(root,base/'evaluation/screen/result.json'),
                               'basis':f'{deep}-{shallow}','steps':512})
    setting={**cfg,'labels':{**cfg['labels'],'steps':512},
             'screen':{**cfg['screen'],'opening_seed':73173000}}
    labelled=generate(root,child,setting,run,dataset,probe=False,
                      reuse=bound(root,base/'labels/full/result.json'))
    print('C6 R5K labels complete',labelled['summary']['train']['roots'],flush=True)
    trained=train(root,child,setting,run,config,names=(shallow,deep,SUPERVISED),reuse_d10_indices=True)
    scores=compare(root,child,setting,run,'screen',trained['players'],previous=previous)
    report={'passed':scores['passed'],'phase':'R5K','deep':deep,'shallow':shallow,'steps':512,
            'labels':bound(root,child/'labels/full/result.json'),'training':bound(root,child/'training/result.json')}
    if scores['passed']:
        report['screen']=bound(root,child/'evaluation/screen/result.json')
        report['paired_deep_minus_shallow']=scores['comparisons'][f'{deep}-{shallow}']
        report['candidates']=screen_candidates(scores,(deep,shallow))
    else:
        report['status']=scores.get('status','incomplete')
    _write(child/'result.json',report)
    return report


def replicate(root,base,cfg,run,config,confirmed,previous):
    original=confirmed['tested_model']
    name,_,step=original.partition('-')
    if name=='S':
        raise ValueError('pure continuation cannot be a C6 candidate')
    child=base/'replication'
    child.mkdir(exist_ok=True)
    trained=train(root,child,cfg,run,config,names=(name,SUPERVISED),seed=1730,
                  provided_labels=bound(root,base/'labels/full/result.json'),
                  beta_override=read(base/'training/result.json')['search_beta'] if name=='T5' else None)
    model=trained['players'][name]
    if step and int(step)!=256:
        dev=read(_binding(root,cfg['c5_dataset']))['dev']
        probe=list(islice(read_jsonl(_binding(root,dev)),32))
        model=export_checkpoints(root,child/'staged-models',trained['arms'][name]['result'],
                                 (int(step),),probe,1730)[int(step)]
    setting={**cfg,'confirm':{**cfg['confirm'],'opening_seed':73176000}}
    scores=confirm(root,child,setting,run,{k:trained['players'][k] for k in ('H0',SUPERVISED)},
                   (original,model),previous)
    report={'passed':scores['passed'],'seed':1730,'name':original,
            'single_seed_gate_passed':scores.get('single_seed_gate_passed',False),
            'training':bound(root,child/'training/result.json')}
    if (child/'evaluation/confirm/result.json').is_file():
        report['confirmation']=bound(root,child/'evaluation/confirm/result.json')
    else:
        report['status']=scores.get('status','incomplete')
    _write(child/'result.json',report)
    return report


def follow_up(root,base,cfg,run,config):
    mark=base/'followup-status.json'
    _write(mark,{'phase':'awaiting_primary','champion':'H0'})
    status=wait_receipt(base,'result.json','pipeline.log',run['deadline']-900)
    previous=history_refs(root,base)
    report={'passed':True,'champion':'H0','primary':bound(root,base/'result.json'),
            'expansion_status':'not_triggered','replication_status':'not_triggered'}
    if status.get('single_seed_gate_passed') and time.time()+9000<run['deadline']:
        state={**report,'phase':'cross_seed'};_write(mark,state)
        confirmation=read(_binding(root,status['confirmation']))
        replicated=replicate(root,base,cfg,run,config,confirmation,previous)
        report['replication']=bound(root,base/'replication/result.json')
        report['replication_status']='complete' if replicated['passed'] else replicated.get('status','incomplete')
        report['cross_seed_gate_passed']=replicated['single_seed_gate_passed']
        if 'confirmation' in replicated:
            previous.append(replicated['confirmation'])
    elif status.get('single_seed_gate_passed'):
        report['replication_status']='pending_budget'
    screen=read(_binding(root,status['screen']))
    recipe=expansion_recipe(root,base,screen)
    if recipe and not report.get('cross_seed_gate_passed'):
        if time.time()+5400<run['deadline']:
            state={**report,'phase':'R5K_expansion','recipe':list(recipe)};_write(mark,state)
            result=one_expansion(root,base,cfg,run,config,*recipe,previous)
            report['expansion']=bound(root,base/'expansion/result.json')
            report['expansion_status']='complete' if result['passed'] else result.get('status','incomplete')
        else:
            report['expansion_status']='pending_budget'
    report['phase']='complete'
    _write(mark,report)
    _write(base/'followup.json',report)
    return report
