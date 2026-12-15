"""Optional C7 soft-WLD pilot with indexed, reproducible stochastic continuations."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import os
import random
from statistics import mean
import time

from .c3_rollouts import bound, evaluators, label, read, search_target, search_turn, write_rows
from .c3_training import read_jsonl
from .c7_labels import child_search
from .engine.game import Game
from .engine.rules import Move, Position, adjudicate
from .engine.verification import independent_moves, independent_play, replay
from .restart_matches import _binding, _write

BUDGET = 768
DRAWS = 8
SOFT_MARGIN = .03
EXPLORATION_PLIES = (0, 4, 8, 12)


def action(position, index, rng, model, portable, deadline, *, policy=None):
    guard = lambda: time.time()>=deadline
    settings = policy or {'nodes': BUDGET, 'gap': SOFT_MARGIN, 'exploration': EXPLORATION_PLIES, 'guard': 30}
    budget = settings['nodes']
    decision = search_turn(position, model, budget, settings['guard'], guard)
    if (decision['stop_reason'] in ('cancelled','time_budget') or not decision['completed_depth']):
        raise TimeoutError('rollout search guard fired')
    best = tuple(decision['move'])
    info = {'move':list(best),'root_nodes':decision['nodes'],'raw':decision['value'],
            'depth':decision['completed_depth'],'reason':'fixed_policy'}
    if policy is not None:
        info.update({'pv': decision['pv'], 'seconds': decision['seconds'], 'stop': decision['stop_reason']})
    if index not in settings['exploration']:
        return best, info
    state = position.to_dict()
    q, kind, _ = search_target(state,decision,portable)
    if kind=='terminal' and q==1:
        info['reason'] = 'protect_proven_win'
        return best, info
    alternatives = sorted(set(independent_moves(state))-{best})
    options = [best,*rng.sample(alternatives,min(len(alternatives),3))]
    measured = []
    for move in options:
        child = independent_play(state,move)
        scores = child_search(state,child,model,portable,budget,deadline)
        if 'q' not in scores:
            raise TimeoutError('rollout candidate search guard fired')
        measured.append({'move':list(move),**scores})
    cap = measured[0]['q']
    eligible = [row for row in measured if row['q']>=cap-settings['gap']
                and (cap==-1 or row['q']!=-1 or row['kind']=='value')]
    choice = rng.choice(eligible)
    info.update({'move':choice['move'],'reason':'seeded_near_best','candidate_audit':measured,
                 'eligible':[x['move'] for x in eligible]})
    return tuple(choice['move']), info


def rollout(source, index, model, portable, deadline):
    seed = int.from_bytes(sha256(f"c7-soft-wld:{source['id']}:{index}".encode()).digest()[:8],'big')
    rng = random.Random(seed)
    game = Game(Position.from_dict(source['state']))
    turns = []
    while adjudicate(game.position) is None:
        if time.time()>=deadline:
            raise TimeoutError('rollout wall-clock slice reached')
        move, info = action(game.position,len(turns),rng,model,portable,deadline)
        game.push(Move(*move))
        turns.append(info)
    record = game.to_dict()
    assert replay(record)[0]==source['state']
    last = record['result']
    return {'root':source['id'],'split':source['split'],'history':source['history_ref'],'seed':seed,'replicate':index,
            'label_wld':label(last['winner'],source['state']['side']),'outcome':last,
            'plies':len(turns),'log':record,'turns':turns}


def lane(root, folder, jobs, frozen, deadline, cpu):
    os.sched_setaffinity(0,{cpu})
    actors, portable = evaluators(root,{'H0':frozen['players']['H0']})
    answers = []
    for source,index in jobs:
        path = folder/f"{source['id'].replace(':','-')}-{index}.json"
        if path.is_file():
            result = read(path)
            if result['root']!=source['id'] or result['replicate']!=index:
                raise ValueError('stored C7 rollout does not match its frozen task')
        else:
            if time.time()>=deadline:
                break
            try:
                result = rollout(source,index,actors['H0'],portable['H0'],deadline)
            except TimeoutError as error:
                failure = folder/f"{source['id'].replace(':','-')}-{index}.failure.json"
                _write(failure,{'reason':str(error),'root':source['id'],'replicate':index})
                continue
            _write(path,result)
        answers.append({**bound(root,path),'root':source['id'],'index':index})
    return answers


def run_batch(root, folder, rows, frozen, deadline, cpus):
    jobs = [(row,index) for row in rows for index in range(DRAWS)]
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        pending = [pool.submit(lane,root,folder,jobs[i::len(cpus)],frozen,deadline,cpu)
                   for i,cpu in enumerate(cpus)]
        return [task for job in pending for task in job.result()]


def wld_summaries(root, refs):
    groups = {}
    for ref in refs:
        row = read(_binding(root,ref))
        groups.setdefault(row['root'],[]).append(row)
    reports = []
    for key,rows in sorted(groups.items()):
        rows.sort(key=lambda row:row['replicate'])
        ends = dict(Counter(row['outcome']['reason'] for row in rows))
        if len(rows)!=DRAWS:
            reports.append({'root':key,'split':rows[0]['split'],'replicates':len(rows),'endings':ends})
            continue
        labels = [row['label_wld'] for row in rows]
        full = [mean(vector) for vector in zip(*labels)]
        first = [mean(vector) for vector in zip(*labels[:4])]
        second = [mean(vector) for vector in zip(*labels[4:])]
        hashes = {sha256(bytes(i for turn in row['turns'] for i in turn['move'])).hexdigest() for row in rows}
        reports.append({'root':key,'split':rows[0]['split'],'replicates':DRAWS,'wld':full,'first4':first,'last4':second,
                        'first4_to_last4_sse':sum((a-b)**2 for a,b in zip(first,second)),
                        'first_one_hot_to_last4_sse':sum((a-b)**2 for a,b in zip(labels[0],second)),
                        'distinct_trajectories':len(hashes),'endings':ends})
    return reports


def followup(root, base, cfg, run):
    started = time.time()
    folder = base/'rollouts'
    entries = folder/'games'
    entries.mkdir(parents=True, exist_ok=True)
    output = folder/'result.json'
    if output.is_file():
        return read(output)
    if started + 1200 >= run['deadline']:
        report = {'status':'skipped_budget','passed':True,'complete_roots':0,'complete_rollouts':0}
        _write(output,report)
        return report
    labelled = read(base/'labels/full.json')
    frozen = read(base/'protocol/inputs.json')
    eligible = [row for row in read_jsonl(_binding(root,labelled['rows'])) if row['id'] not in labelled['excluded']]
    rng = random.Random(cfg['seed']+799)
    groups = [rng.sample([row for row in eligible if row['split']==split],32) for split in ('train','dev')]
    roots = [row for pair in zip(*groups) for row in pair]
    write_rows(folder/'roots.jsonl', roots)
    _write(folder/'design.json',{'budget':BUDGET,'replicates':DRAWS,'near_best_gap':SOFT_MARGIN,
                                'exploration_relative_plies':EXPLORATION_PLIES,'source':labelled['rows'],
                                'model':frozen['players']['H0'],'root_ids':[row['id'] for row in roots]})
    cpus = cfg['workers']
    hard_deadline = min(run['deadline']-180,started+3600)
    pilot = run_batch(root,entries,roots[:8],frozen,min(hard_deadline,started+900),cpus)
    elapsed = time.time()-started
    estimate = elapsed*7
    scale = len(pilot)==8*DRAWS and time.time()+estimate*1.15 < hard_deadline
    refs = pilot + (run_batch(root,entries,roots[8:],frozen,hard_deadline,cpus) if scale else [])
    report = wld_summaries(root,refs)
    complete = [row for row in report if row['replicates']==DRAWS]
    write_rows(folder/'index.jsonl', refs)
    write_rows(folder/'summaries.jsonl', report)
    details = {'passed':True,'status':'complete' if len(complete)==64 else 'pilot_only',
               'complete_roots':len(complete),'complete_rollouts':len(refs),'distinct_mean':
                   mean(row['distinct_trajectories'] for row in complete) if complete else None,
               'first4_vs_last4_sse':mean(row['first4_to_last4_sse'] for row in complete) if complete else None,
               'one_vs_last4_sse':mean(row['first_one_hot_to_last4_sse'] for row in complete) if complete else None,
               'pilot_wall_seconds':elapsed,'projected_remaining_wall_seconds':estimate,
               'wall_seconds':time.time()-started,'worker_count':len(cpus),'expanded_after_pilot':scale}
    _write(output,details)
    return details
