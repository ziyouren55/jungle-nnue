"""C6 frozen early-checkpoint and held-out paired evaluations."""
from pathlib import Path
import time

import torch

from .c3_evaluation import native_binding
from .c3_rollouts import MODEL_SPEC, bound, read
from .c3_training import read_jsonl, verified_export
from .c3a_e0 import prior_rollout_families
from .c4_evaluation import run_phase
from .c5_evaluation import openings_protection, pair_differences, tactical_guard
from .pikafish_transfer.relation_model import RelationNetwork, tensors
from .restart_matches import _binding, _write, make_openings
from .value_training import weight_hash


def export_checkpoints(root, target, model_result, wanted, probe, seed):
    target.mkdir(parents=True, exist_ok=True)
    source = read(_binding(root, model_result))
    refs = {int(Path(item['path']).stem.split('-')[-1]):item for item in source['checkpoints']}
    spec = {**MODEL_SPEC, 'hidden':512}
    inputs = tensors(probe, spec)[0]
    model = RelationNetwork(spec, seed=seed)
    players = {}
    for step in wanted:
        ref = refs[step]
        saved = torch.load(_binding(root, ref),weights_only=True,map_location='cpu')
        if saved['step'] != step or saved['binding'] != source['binding']:
            raise ValueError('C6 checkpoint receipt differs from originating experiment')
        model.load_state_dict(saved['model'], strict=True)
        output = target/f'step-{step:06d}.json'
        identity = {'source_checkpoint':ref,'source_arm':model_result,'steps':step,
                    'weights_sha256':weight_hash(model),'purpose':'c6-checkpoint-evaluation'}
        error = verified_export(output,model,identity,inputs,probe)
        players[step] = {'model':bound(root,output),'source_checkpoint':ref,'portable_error':error}
    _write(target/'result.json', {str(key):value for key,value in players.items()})
    return {key:value['model'] for key,value in players.items()}


def protection(root, cfg, previous):
    c5 = read(_binding(root,cfg['c5_config']))
    training = read(_binding(root,cfg['c5_training']))
    final = read(_binding(root,cfg['c5_final']))
    if final['training'] != cfg['c5_training'] or not training['passed']:
        raise ValueError('C6 C5 training ancestry differs')
    protected, sample = openings_protection(root,root/c5['output'])
    existing,_ = prior_rollout_families(root,[cfg['c5_evaluation'],cfg['c5_search'],*previous])
    return protected | existing,sample


def compare(root, base, cfg, run, phase, players, previous=(), pairs=None):
    phase_path = base/'evaluation'/phase
    phase_path.mkdir(parents=True,exist_ok=True)
    menu = cfg[phase]
    parent = {**read(_binding(root,cfg['parent'])), 'cpus':cfg['early_cpus'] if phase=='early' else cfg['cpus']}
    native_binding(root,parent)
    path = phase_path/'result.json'
    if path.exists():
        results = read(path)
        if results.get('players',players)!=players:
            raise ValueError('C6 completed evaluation player list changed')
        if results['passed'] and (pairs is not None or 'comparisons' in results):
            return results
    if time.time()+menu['seconds']+menu['recovery_seconds']+900 > run['deadline']:
        return {'passed':False,'status':'pending_budget'}
    protected,sample = protection(root,cfg,previous)
    openings = make_openings(menu,protected)['games']
    if pairs is None:
        pairs=tuple((name,'Misty-D4') for name in players)
        misty_only=True
    else:
        misty_only=False
    c5cfg=read(_binding(root,cfg['c5_config']))
    tactics=tactical_guard(root,phase_path,c5cfg,players)
    results=run_phase(root,phase_path,pairs,openings,players,parent,menu,sample)
    results['players']=players
    results['tactical_guards']=tactics['guards']
    if results['passed'] and misty_only:
        results['comparisons']=pair_differences(results['games'],players,cfg['seed'],menu['bootstrap_samples'])
    _write(path,results)
    return results


def early(root, base, cfg, run):
    c5 = read(_binding(root,cfg['c5_training']))
    data = read(_binding(root,cfg['c5_dataset']))
    torch.set_num_threads(1)
    from itertools import islice
    probe=list(islice(read_jsonl(_binding(root,data['dev'])),32))
    earlier=export_checkpoints(root,base/'early-models',c5['arms']['D10']['result'],
                               (32,64,128,256),probe,cfg['seed'])
    players={'H0':c5['players']['H0'],'S-80':c5['players']['S-80'],
             'D10-512':c5['players']['D10'],**{f'D10-{n}':v for n,v in earlier.items()}}
    report=compare(root,base,cfg,run,'early',players)
    if report['passed']:
        eligible=[f'D10-{n}' for n in earlier if report['tactical_guards'][f'D10-{n}']['passed']]
        if eligible:
            rank=max(eligible,key=lambda name:(report['comparisons'][f'{name}-H0']['difference'],
                                              -int(name.split('-')[-1])))
            report['best_early_vs_h0']=rank
            report['early_above_h0']=report['comparisons'][f'{rank}-H0']['difference']>0
        _write(base/'evaluation/early/result.json',report)
    return report
