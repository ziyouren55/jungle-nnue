"""C6 fixed-endpoint evaluation and conditional independent confirmation."""
from itertools import islice
import time

from .c3_rollouts import bound, read
from .c3_training import read_jsonl
from .c5_evaluation import pair_differences
from .c6_evaluation import compare, export_checkpoints
from .c6_tactics import complex_tactics
from .c6_training import train
from .restart_matches import _binding, _write

PRIMARY=('T2','T4','T5')
SUPERVISED='S-80-C6'


def wait_receipt(base, relative, logfile, deadline, final_log=False):
    path=base/relative
    while True:
        if time.time()>=deadline:
            raise TimeoutError(f'C6 did not complete {relative} within budget')
        log=base/logfile
        tail = b''
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-10000))
                tail = stream.read()
            if b'Traceback (most recent call last):' in tail:
                raise RuntimeError(f'C6 {logfile} has an error')
        if path.exists() and (not final_log or any(line.startswith(b'{"expected"') for line in tail.splitlines())):
            break
        time.sleep(10)
    receipt=read(path)
    if not receipt['passed']:
        raise ValueError(f'C6 does not have successful {relative}')
    return receipt


def screen_candidates(result, names):
    scored=result['comparisons']
    eligible=[name for name in names if result['tactical_guards'][name]['passed']
              and scored[f'{name}-H0']['difference']>=.05
              and scored[f'{name}-{SUPERVISED}']['difference']>=0]
    return sorted(eligible,key=lambda name:(-scored[f'{name}-H0']['difference'],name))


def select_early(root,base,cfg,run,screen,training,previous):
    candidates=sorted(PRIMARY,key=lambda name:(-screen['comparisons'][f'{name}-H0']['difference'],name))[:2]
    c5=read(_binding(root,cfg['c5_dataset']))
    probe=list(islice(read_jsonl(_binding(root,c5['dev'])),32))
    players={name:training['players'][name] for name in ('H0',SUPERVISED)}
    for name in candidates:
        result=training['arms'][name]['result']
        checkpoints=export_checkpoints(root,base/'selection-models'/name,result,(64,128),probe,cfg['seed'])
        players.update({f'{name}-{step}':ref for step,ref in checkpoints.items()})
        players[f'{name}-256']=training['players'][name]
    scores=compare(root,base,cfg,run,'selection',players,previous=previous)
    if not scores['passed']:
        return scores,None,[]
    eligible=screen_candidates(scores,[name for name in players if name not in ('H0',SUPERVISED)])
    eligible.sort(key=lambda name:(-scores['comparisons'][f'{name}-H0']['difference'],int(name.split('-')[-1]),name))
    receipt=bound(root,base/'evaluation/selection/result.json')
    return scores,receipt,[(name,players[name]) for name in eligible[:2]]


def confirm(root,base,cfg,run,refs,candidate,previous):
    name,model=candidate
    players={**refs,name:model}
    pairs=tuple((label,'Misty-D4') for label in players)+((name,'H0'),(name,SUPERVISED))
    scores=compare(root,base,cfg,run,'confirm',players,previous=previous,pairs=pairs)
    if not scores['passed']:
        return scores
    pairscores=[(scores['pairings'][f'{name}/{other}']['score_fraction'],
                 scores['pairings'][f'{name}/{other}']['opening_bootstrap_95'][0]) for other in refs]
    external=pair_differences([g for g in scores['games'] if g['assignment']['pair'][1]=='Misty-D4'],
                              players,cfg['seed'],cfg['confirm']['bootstrap_samples'])
    delta=external[f'{name}-H0']
    passed=(all(point>=.55 and lower>.5 for point,lower in pairscores)
            and delta['difference']>=.05 and delta['opening_bootstrap_95'][0]>0
            and external[f'{name}-{SUPERVISED}']['difference']>=-.05
            and scores['tactical_guards'][name]['passed'])
    scores['comparisons']=external
    scores['single_seed_gate_passed']=passed
    scores['tested_model']=name
    _write(base/'evaluation/confirm/result.json',scores)
    return scores


def run_pipeline(root,base,cfg,run,config):
    mark=base/'status.json'
    state={'passed':False,'champion':'H0','phase':'awaiting_labels'}
    _write(mark,state)
    wait_receipt(base,'labels/full/result.json','labels.log',min(run['deadline'],run['started']+6000))
    state['phase']='training';_write(mark,state)
    trained=train(root,base,cfg,run,config)
    state['phase']='awaiting_early';_write(mark,state)
    wait_receipt(base,'evaluation/early/result.json','early.log',min(run['deadline'],run['started']+7800),final_log=True)
    previous=[bound(root,base/'evaluation/early/result.json')]
    players=trained['players']
    state['phase']='complex_tactics';_write(mark,state)
    tactics=complex_tactics(root,base,cfg,players)
    state['phase']='screen';_write(mark,state)
    screen=compare(root,base,cfg,run,'screen',players,previous=previous)
    state['training']=bound(root,base/'training/result.json')
    if not screen['passed']:
        state['phase']='screen_incomplete';_write(mark,state)
        return state
    state['screen']=bound(root,base/'evaluation/screen/result.json')
    state['tactics']=bound(root,base/'tactics/result.json')
    previous.append(state['screen'])
    qualified=screen_candidates(screen,[name for name in trained['arms'] if name != SUPERVISED])
    shortlist=[(name,players[name]) for name in qualified[:2]]
    state['fixed_end_candidates']=qualified
    if not shortlist:
        state['phase']='early_selection';_write(mark,state)
        selected,receipt,shortlist=select_early(root,base,cfg,run,screen,trained,previous)
        state['selection_status']='complete' if selected['passed'] else selected.get('status','incomplete')
        if receipt:
            state['selection']=receipt
            previous.append(receipt)
    state['confirmation_candidates']=[name for name,_ in shortlist]
    state['phase']='confirmation' if shortlist else 'complete'
    if shortlist:
        _write(mark,state)
        result=confirm(root,base,cfg,run,{key:players[key] for key in ('H0',SUPERVISED)},shortlist[0],previous)
        state['confirmation_status']='complete' if result['passed'] else result.get('status','incomplete')
        if (base/'evaluation/confirm/result.json').is_file():
            state['confirmation']=bound(root,base/'evaluation/confirm/result.json')
        state['single_seed_gate_passed']=result.get('single_seed_gate_passed',False)
    state['expansion_signal']=max(screen['comparisons'][f'{deep}-{shallow}']['difference']
                                  for deep,shallow in (('T2','T1'),('T4','T3')))>=.05
    state['expansion_executed']=False
    state['additional_training_seed_executed']=False
    state['soft_rollouts_executed']=False
    state['phase']='complete'
    state['passed']=True
    _write(mark,state)
    _write(base/'result.json',state)
    return state
