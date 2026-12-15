"""Frozen C8 continuation schedules with independent terminal receipts."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import os
import random
from statistics import median
import time

from .c3_rollouts import RULES, bound, evaluators, label, read, write_rows
from .c3_training import read_jsonl
from .c7_rollouts import action
from .engine.game import Game
from .engine.rules import Move, Position, adjudicate
from .engine.verification import digest, independent_outcome, replay
from .restart_matches import _binding, _family, _write


def candidates(root, base, cfg):
    directory = base/'data'
    directory.mkdir(parents=True, exist_ok=True)
    output = directory/'selection.json'
    if output.is_file():
        saved = read(output)
        return {name:list(read_jsonl(_binding(root,ref))) for name,ref in saved['roots'].items()},saved
    c6 = read(_binding(root,cfg['c6_config']))
    dataset = read(_binding(root,cfg['c6_labels']))
    production = read(_binding(root,c6['c5_production']))
    assignment = read(_binding(root,read(_binding(root,c6['c5_dataset']))['assignment']))
    records = {g['id']:g for g in read_jsonl(_binding(root,production['game_index']))}
    blocked = {r['group_id'] for r in read_jsonl(_binding(root,cfg['c7_soft_roots']))}
    by_game = defaultdict(list)
    for row in read_jsonl(_binding(root,dataset['rows'])):
        if assignment[row['game_id']] != [row['group_id'],row['split']]:
            raise ValueError('C8 held-out lineage changed')
        if row['group_id'] not in blocked and row['legal']:
            by_game[row['game_id']].append(row)
    rng = random.Random(cfg['seed']+800)
    bins = defaultdict(list)
    for game_id, rows in sorted(by_game.items()):
        row = rng.choice(rows)
        state = row['state']
        info = records[game_id]
        side = state['side']
        key = (row['split'],info['opponent'],side,min(3,state['ply']//50),row['z'].index(1),
               row['static_wld'][2]>=.9,abs(row['v0'])>=.03)
        bins[key].append({k:row[k] for k in ('id','split','game_id','group_id','family','state','static_wld','v0','z')}
                         | {'opponent':info['opponent'],'history_ref':info['game']})
    ranking = defaultdict(list)
    for key, group in sorted(bins.items()):
        rng.shuffle(group)
        ranking[key[0]].extend(((i+rng.random())/len(group),row) for i,row in enumerate(group))
    selected = {name:[r for _,r in sorted(values,key=lambda item:item[0])] for name,values in ranking.items()}
    identifiers = {name:{r['group_id'] for r in rows} for name,rows in selected.items()}
    if identifiers['train'] & identifiers['dev'] or any(len(identifiers[k])!=len(v) for k,v in selected.items()):
        raise ValueError('C8 roots are not independent across source game groups')
    receipts = {}
    for split, rows in selected.items():
        for row in rows:
            state = row['state']
            log = read(_binding(root,row['history_ref']))['log']
            if state['rules'] != RULES or independent_outcome(state) is not None:
                raise ValueError('C8 sampled an invalid initial state')
            if log['moves'][state['ply']-1]['position_sha256'] != digest(state):
                raise ValueError('C8 initial state not bound to its source move')
        path = directory/f'{split}-pool.jsonl'
        write_rows(path,rows)
        receipts[split] = bound(root,path)
    if len(selected['train'])<256 or len(selected['dev'])<32:
        raise ValueError('C8 source pool lacks the frozen nested sample')
    report = {'roots':receipts,'counts':{k:len(v) for k,v in selected.items()},
              'source':cfg['c6_labels'],'excluded_source_groups':len(blocked),
              'choices':'one root per source game; stratified proportional order'}
    _write(output,report)
    return selected,report


def trial_identity(row, policy, replicate, cfg, model):
    root_id = row['id']
    # Shared per-root random stream makes shallow/deep outcomes pairable.
    seed = int.from_bytes(sha256(f"c8-p7:{cfg['seed']}:{root_id}:{replicate}".encode()).digest()[:8],'big')
    return {'root_id':root_id,'source_game_id':row['game_id'],'group_id':row['group_id'],'split':row['split'],
            'initial_state_hash':digest(row['state']),'policy_id':policy,'policy':cfg['policies'][policy],
            'replicate_id':replicate,'seed':seed,'root_side':row['state']['side'],'model_sha256':model['sha256'],
            'nominal_nodes':cfg['policies'][policy]['nodes'],'source_game':row['history_ref']}


def continuation(row, setting, fast, portable, deadline):
    started = time.monotonic()
    rng = random.Random(setting['seed'])
    game = Game(Position.from_dict(row['state']))
    turns = []
    while adjudicate(game.position) is None:
        if time.time()>=deadline:
            raise TimeoutError('C8 wall-clock collection cap')
        move, info = action(game.position,len(turns),rng,fast,portable,deadline,policy=setting['policy'])
        game.push(Move(*move))
        turns.append(info)
    log = game.to_dict()
    states = replay(log)
    if states[0]!=row['state'] or not turns:
        raise ValueError('C8 initial state or genuine terminal replay failed')
    outcome = log['result']
    abbreviated = bytes(square for turn in turns for square in turn['move'])
    cost = sum(t['root_nodes']+sum(x['nodes'] for x in t.get('candidate_audit',[])) for t in turns)
    return {'binding':setting,'verified':True,'failure_reason':None,'log':log,'turns':turns,
            'winner':outcome['winner'],'terminal_reason':outcome['reason'],
            'wld':label(outcome['winner'],setting['root_side']),'trajectory_hash':sha256(abbreviated).hexdigest(),
            'plies':len(turns),'actual_nodes_total':cost,'wall_seconds':time.monotonic()-started,
            'families':sorted({_family(Position.from_dict(s)) for s in states})}


def lane(root, base, jobs, cfg, model, deadline, cpu):
    os.sched_setaffinity(0,{cpu})
    fast, portable = evaluators(root,{'H0':model})
    output = []
    for row, policy, index in jobs:
        key = f"{row['id'].replace(':','-')}-{index}"
        directory = base/'rollouts/games'/policy
        path = directory/f'{key}.json'
        identity = trial_identity(row,policy,index,cfg,model)
        if path.is_file():
            current = read(path)
            if current['binding']!=identity or not current['verified']:
                raise ValueError('C8 saved continuation identity changed')
        else:
            if time.time()>=deadline:
                break
            try:
                current = continuation(row,identity,fast['H0'],portable['H0'],deadline)
            except TimeoutError as error:
                folder = base/'rollouts/failures'/policy
                folder.mkdir(parents=True, exist_ok=True)
                previous = len(list(folder.glob(f'{key}-*.json')))
                _write(folder/f'{key}-{previous:03d}.json',{'binding':identity,'verified':False,
                                                           'failure_reason':str(error)})
                continue
            _write(path,current)
        output.append({**bound(root,path),**identity,'actual_nodes_total':current['actual_nodes_total'],
                       'terminal_reason':current['terminal_reason'],'winner':current['winner'],'wld':current['wld'],
                       'trajectory_hash':current['trajectory_hash'],'plies':current['plies'],
                       'wall_seconds':current['wall_seconds'],'verified':True,'failure_reason':None})
    return output


def collect(root, base, cfg, model, name, requests, deadline):
    folder = base/'rollouts'
    for policy in cfg['policies']:
        (folder/'games'/policy).mkdir(parents=True, exist_ok=True)
    started = time.time()
    jobs = [(row,policy,index) for policy, rows, repeats in requests
            for index in range(repeats) for row in rows]
    plan = {'jobs': [trial_identity(*job,cfg,model) for job in jobs]}
    manifest = folder/f'{name}-schedule.json'
    if manifest.is_file() and read(manifest)!=plan:
        raise ValueError('C8 scheduled continuation identities changed')
    _write(manifest,plan)
    cpus = cfg['workers']
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        pending = [pool.submit(lane,root,base,jobs[i::len(cpus)],cfg,model,deadline,cpu)
                   for i,cpu in enumerate(cpus)]
        results = [item for job in pending for item in job.result()]
    index = folder/f'{name}-index.jsonl'
    write_rows(index,results)
    return {'index':bound(root,index),'schedule':bound(root,manifest),'expected':len(jobs),'completed':len(results),
            'wall_seconds':time.time()-started,'workers':len(cpus),
            'actual_nodes':sum(x['actual_nodes_total'] for x in results),
            'worker_seconds':sum(x['wall_seconds'] for x in results),
            'endings':dict(Counter(x['terminal_reason'] for x in results))}


def probe(root,base,cfg,run):
    folder = base/'rollouts'
    saved = folder/'probe.json'
    if saved.is_file():
        report = read(saved)
        for ref in report['policies'].values(): _binding(root, ref['index'])
        return report
    selected,_ = candidates(root,base,cfg)
    rows = selected['train'][:6]+selected['dev'][:2]
    model = read(_binding(root,cfg['c7_frozen']))['players']['H0']
    reports = {}
    for name,n in (('low',4),('high',2)):
        reports[name] = collect(root,base,cfg,model,f'probe-{name}',[(name,rows,n)],
                                min(run['deadline']-cfg['reserve_seconds'],time.time()+850))
        found = list(read_jsonl(_binding(root,reports[name]['index'])))
        lengths = sorted(x['plies'] for x in found)
        if lengths:
            reports[name]['plies_p50_p90'] = [median(lengths),lengths[round(.9*(len(lengths)-1))]]
        print('C8 probe',name,reports[name]['completed'],'of',reports[name]['expected'],
              'elapsed',round(reports[name]['wall_seconds'],1),flush=True)
    report = {'passed':all(x['completed']==x['expected'] for x in reports.values()),'policies':reports}
    _write(saved,report)
    return report


def main_collection(root,base,cfg,run):
    folder = base/'rollouts'
    report_path = folder/'main.json'
    if report_path.is_file():
        return read(report_path)
    previous = read(folder/'probe.json')
    if not previous['passed']:
        raise ValueError('C8 probe did not independently verify all tasks')
    model = read(_binding(root,cfg['c7_frozen']))['players']['H0']
    pool,_ = candidates(root,base,cfg)
    sample = previous['policies']['low']
    rate = max(sample['wall_seconds'], sample['worker_seconds']/sample['workers']) / sample['completed']
    planned = folder/'main-design.json'
    if planned.is_file():
        design = read(planned)
    else:
        large_seconds = rate*8*(256+32)*1.2
        use_large = large_seconds <= 10000 and time.time()+large_seconds+10800 < run['deadline']
        design = {'train_roots':256 if use_large else 128,'dev_roots':32,'repeats':8,
                  'estimated_large_seconds_with_margin':large_seconds,'pilot_seconds_per_rollout':rate}
        _write(planned,design)
    selected = pool['train'][:design['train_roots']]+pool['dev'][:design['dev_roots']]
    print('C8 main collection',design,flush=True)
    report = collect(root,base,cfg,model,'main',[('low',selected,8)],
                     min(run['deadline']-cfg['reserve_seconds']-2200,time.time()+11200))
    if report['completed']<report['expected'] and time.time()+180<run['deadline']-cfg['reserve_seconds']-2200:
        report = collect(root,base,cfg,model,'main',[('low',selected,8)],
                         min(run['deadline']-cfg['reserve_seconds']-2200,time.time()+1500))
    report.update({'design':design,'passed':report['completed']/report['expected']>=cfg['minimum_completed_fraction']})
    _write(report_path,report)
    return report
