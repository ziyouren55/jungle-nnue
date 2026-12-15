"""Frozen C7 match schedules, training gates, and optional follow-up."""
from collections import Counter
import os
import subprocess
import time

from .c3_evaluation import native_binding
from .c3_rollouts import bound, evaluators, read, rules_families, search_target, search_turn, write_rows
from .c3_training import read_jsonl
from .c4_evaluation import run_phase
from .c5_evaluation import pair_differences, tactical_guard
from .c6_evaluation import protection
from .c6_pipeline import wait_receipt
from .c7_training import CONTRASTS, SUPERVISOR, train
from .engine.rules import Position
from .engine.verification import replay
from .restart_matches import _binding, _write, make_openings


def frozen_inputs(root, base, cfg):
    folder = base/'protocol'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'inputs.json'
    if path.exists():
        saved = read(path)
        for ref in (*saved['players'].values(), *saved['opening_sets'].values(), saved['training_families'],
                    saved['native'], *saved['historical_checkpoints'].values()):
            _binding(root, ref)
        return saved
    c6 = read(_binding(root,cfg['c6_config']))
    parent = read(_binding(root,c6['parent']))
    native_binding(root,parent)
    core = read(_binding(root,cfg['c6_training']))
    early = read(_binding(root,cfg['c6_early']))
    expansion = read(_binding(root,cfg['c6_r5k']))
    players = {'H0':core['players']['H0'], 'T1-256':core['players']['T1'], 'T2-256':core['players']['T2'],
               'D10-128':early['players']['D10-128'], 'R5K-T3-512':expansion['players']['T3'],
               'S-80-256':core['players']['S-80-C6'], 'S-80-512':expansion['players']['S-80-C6']}
    for ref in players.values():
        _binding(root, ref)
    checkpoints = {name:read(_binding(root, ref))['provenance']['source_checkpoint']
                   for name,ref in players.items() if name=='D10-128'}
    checkpoints['H0'] = parent['checkpoint']
    for name, model, source in (
        ('T1-256','T1',core),('T2-256','T2',core),('S-80-256','S-80-C6',core),
        ('R5K-T3-512','T3',expansion),('S-80-512','S-80-C6',expansion),
    ):
        history = read(_binding(root,source['arms'][model]['result']))
        checkpoints[name] = history['checkpoints'][-1]
    for ref in checkpoints.values():
        _binding(root, ref)
    protected, training = protection(root,c6,cfg['history'])
    opening_sets = {}
    for name, settings in cfg['openings'].items():
        opens = make_openings({'opening_count':settings['count'],'opening_seed':settings['seed'],'opening_plies':16},
                              protected)
        path_opening = folder/f'opening-{name}.json'
        _write(path_opening,opens)
        for opening in opens['games']:
            protected.update(rules_families(replay(opening['log'])))
        opening_sets[name] = bound(root,path_opening)
    _write(folder/'training-families.json',sorted(training))
    saved = {'players':players, 'historical_checkpoints':checkpoints,
             'native':parent['native_binary'],'opening_sets':opening_sets,
             'training_families':bound(root,folder/'training-families.json'),
             'historical_match_sources':cfg['history'],'protected_families_total':len(protected)}
    _write(path,saved)
    return saved


def tactics(root, folder, cfg, c6, players):
    c5 = read(_binding(root,c6['c5_config']))
    simple = tactical_guard(root,folder,c5,players)
    original = read(_binding(root,cfg['tactics']))
    probes = list(read_jsonl(_binding(root,original['answers'])))
    if len(probes)!=32 or len(simple['results'])!=18:
        raise ValueError('C7 requires the inherited 18 simple and 32 independently proved complex cases')
    fast, portable = evaluators(root,players)
    scores, regressions = Counter(), Counter()
    for case in probes:
        state = case['position']
        p = Position.from_dict(state)
        results = {}
        for name, model in fast.items():
            decision = search_turn(p,model,960,20,None)
            value, kind, error = search_target(state,decision,portable[name])
            correct = decision['move'] in case['proof']['acceptable']
            scores[name] += correct
            results[name] = {'move':decision['move'],'q':value,'kind':kind,'pv':decision['pv'],
                             'portable_error':error,'correct':correct}
        for name, info in results.items():
            regressions[name] += not info['correct'] and results['H0']['correct']
        case['c7_results'] = results
    dest = folder/'tactics'/'complex.jsonl'
    write_rows(dest,probes)
    return {'source':cfg['tactics'],'complex':bound(root,dest),'complex_correct':dict(scores),
            'complex_regressions':dict(regressions),'guards':{name:simple['guards'][name]['passed']
                                                              and regressions[name]==0 for name in players}}


def matches(root, base, cfg, run, frozen, stage, players, direct=(), *, seconds=3300, cpus=None, tactical=False):
    parent = read(_binding(root,read(_binding(root,cfg['c6_config']))['parent']))
    parent = {**parent,'cpus':cfg['workers'] if cpus is None else cpus}
    native_binding(root,parent)
    folder = base/'evaluation'/stage
    path = folder/'result.json'
    if path.exists():
        old = read(path)
        if old['passed'] and old['players']==players and 'comparisons' in old:
            return old
    if time.time()+seconds+cfg['budget_recovery_seconds'] >= run['deadline']:
        return {'passed': False, 'status':'pending_budget','stage':stage}
    ref = frozen['opening_sets'][stage]
    opening_set = read(_binding(root,ref))['games']
    settings = {'opening_count':len(opening_set),'native_opening_count':len(opening_set),
                'nodes':960,'seconds':seconds,'recovery_seconds':cfg['budget_recovery_seconds'],
                'bootstrap_samples':10000}
    folder.mkdir(parents=True, exist_ok=True)
    external = tuple((name,'Misty-D4') for name in players)
    scoped_families = set(read(_binding(root,frozen['training_families'])))
    full = base/'labels/full.json'
    if stage in ('development','confirmation','second_confirmation') and full.is_file():
        labelled = read(full)
        for row in read_jsonl(_binding(root,labelled['rows'])):
            if row['split']=='train' and row['id'] not in labelled['excluded']:
                scoped_families.update(child['family'] for child in row['children'])
    result = run_phase(root,folder,external+direct,opening_set,players,parent,settings,scoped_families)
    result.update({'players':players,'opening_set':ref,'settings':settings,'native':frozen['native']})
    if result['passed']:
        result['comparisons'] = pair_differences([game for game in result['games']
                                                 if game['assignment']['pair'][1]=='Misty-D4'],
                                                players,cfg['seed'],10000)
        if tactical:
            c6 = read(_binding(root,cfg['c6_config']))
            result['tactics'] = tactics(root,folder,cfg,c6,players)
    _write(path,result)
    return result


def history(root, base, cfg, run, config, replicate):
    frozen = frozen_inputs(root,base,cfg)
    if not replicate:
        return matches(root,base,cfg,run,frozen,'history',frozen['players'],
                       (('T2-256','T1-256'),),seconds=3900,cpus=[16,18,20,22])
    c6 = read(_binding(root,cfg['c6_config']))
    from .c6_training import train as historical_train
    folder = base/'historical-seed-1730'
    folder.mkdir(exist_ok=True)
    models = historical_train(root,folder,c6,run,config,names=('T1','T2','S-80-C6'),
                              seed=cfg['second_seed'],provided_labels=cfg['c6_labels'])['players']
    players = {'H0':models['H0'],'T1-256-seed1730':models['T1'],
               'T2-256-seed1730':models['T2'],'S-80-256-seed1730':models['S-80-C6']}
    return matches(root,base,cfg,run,frozen,'replication',players,
                   (('T2-256-seed1730','T1-256-seed1730'),),seconds=3900,cpus=[16,18,20,22])


def passed_confirmation(report, candidate):
    if not report['passed']:
        return False
    direct = [report['pairings'][f'{candidate}/{opponent}'] for opponent in ('H0',SUPERVISOR)]
    misty = report['comparisons'][f'{candidate}-H0']
    return (all(row['score_fraction']>=.55 and row['opening_bootstrap_95'][0]>.5 for row in direct)
            and misty['difference']>=.05 and misty['opening_bootstrap_95'][0]>0
            and report['comparisons'][f'{candidate}-{SUPERVISOR}']['difference']>=0
            and report['tactics']['guards'][candidate])


def confirm(root, base, cfg, run, frozen, players, candidate, stage):
    refs = {name:players[name] for name in ('H0',SUPERVISOR,candidate)}
    competitors = ((candidate,'H0'),(candidate,SUPERVISOR))
    report = matches(root,base,cfg,run,frozen,stage,refs,competitors,seconds=4800,tactical=True)
    return {'candidate':candidate,'complete':report['passed'],'gate_passed':passed_confirmation(report,candidate),
            'status':report.get('status'), 'result':bound(root,base/'evaluation'/stage/'result.json')
                if (base/'evaluation'/stage/'result.json').exists() else None}


def run_suite(root, base, cfg, run, config):
    frozen = frozen_inputs(root,base,cfg)
    state_path = base/'status.json'
    state = {'phase':'waiting_for_labels','passed':False,'champion':'H0'}
    _write(state_path,state)
    wait_receipt(base,'labels/full.json','labels.log',run['deadline']-cfg['confirmation_reserve_seconds'])
    state['phase'] = 'training'
    _write(state_path,state)
    trained = train(root,base,cfg,run,config)
    state['training'] = bound(root,base/'training/result.json')
    state['phase'] = 'development'
    _write(state_path,state)
    screen = matches(root,base,cfg,run,frozen,'development',trained['players'],tactical=True)
    if not screen['passed']:
        state.update({'phase':'development_incomplete','status':screen.get('status')})
        _write(state_path,state)
        return state
    state['development'] = bound(root,base/'evaluation/development/result.json')
    paired = screen['comparisons']
    eligible = sorted((name for name in CONTRASTS[1:] if paired[f'{name}-H0']['difference']>=.05
                       and paired[f'{name}-{SUPERVISOR}']['difference']>=0 and screen['tactics']['guards'][name]),
                      key=lambda name:(-paired[f'{name}-H0']['difference'],-paired[f'{name}-{SUPERVISOR}']['difference'],name))
    state['qualified'] = eligible
    if eligible:
        state['phase'] = 'confirmation'
        _write(state_path,state)
        chosen = eligible[0]
        verified = confirm(root,base,cfg,run,frozen,trained['players'],chosen,'confirmation')
        state['confirmation'] = verified
        if verified['gate_passed'] and time.time()+9000<run['deadline']:
            state['phase'] = 'second_seed'
            _write(state_path,state)
            repeat = train(root,base,cfg,run,config,seed=cfg['second_seed'],names=(chosen,SUPERVISOR))
            state['second_confirmation'] = confirm(root,base,cfg,run,frozen,repeat['players'],chosen,'second_confirmation')
            if state['second_confirmation']['gate_passed']:
                state['promotion_recommended'] = chosen
    state.update({'phase':'complete','passed':True})
    _write(state_path,state)
    _write(base/'result.json',state)
    return state
