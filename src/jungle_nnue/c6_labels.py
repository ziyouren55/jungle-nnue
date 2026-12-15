"""Frozen C6 shallow/deep roots and independent history/label verification."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
import random
from statistics import median, quantiles
import time

from .c3_rollouts import bound, evaluators, label, model_identity, read, search_target, search_turn, write_rows
from .c3_training import read_jsonl, rl_rows
from .engine.context import observation
from .engine.rules import Position
from .engine.verification import digest, independent_moves, replay
from .restart_matches import _binding, _family, _write


def root_id(row):
    return f"{row['game_id']}:{row['position']['ply']}"


def segmented(rows, count, seed):
    order = sorted(rows, key=lambda row: row['position']['ply'])
    if len(order) < count:
        raise ValueError('C6 insufficient roots in one game')
    rng = random.Random(seed)
    return [rng.choice(order[i*len(order)//count:(i+1)*len(order)//count]) for i in range(count)]


def round_robin(rows, number, seed, games):
    rng = random.Random(seed)
    bins = defaultdict(list)
    for row in rows:
        meta = games[row['game_id']]
        phase = min(3, row['position']['ply'] // 50)
        band = min(3, int((1 + row['root_q']) * 2))
        bins[meta['opponent'], row['position']['side'], phase, band,
             row['target_wld'].index(1)].append(row)
    keys = sorted(bins)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(bins[key])
    selected = []
    while len(selected) < number and keys:
        for key in keys.copy():
            selected.append(bins[key].pop())
            if not bins[key]:
                keys.remove(key)
            if len(selected) == number:
                break
    if len(selected) != number:
        raise ValueError('C6 label selection lacks roots')
    return selected


def inventory(root, base, cfg):
    folder = base / 'data'
    folder.mkdir(exist_ok=True)
    receipt = folder / 'dataset.json'
    if receipt.exists():
        result = read(receipt)
        if result['c5_dataset'] != cfg['c5_dataset']:
            raise ValueError('C6 dataset identity changed')
        return result
    source = read(_binding(root, cfg['c5_dataset']))
    production = read(_binding(root, cfg['c5_production']))
    c5_final = read(_binding(root, cfg['c5_final']))
    if not (source['passed'] and production['passed'] and c5_final['passed'] and
            source['source'] == cfg['c5_production'] == c5_final['production']):
        raise ValueError('C6 requires a verified C5 production pool')
    games = {row['id']: row for row in read_jsonl(_binding(root, production['game_index']))}
    train, dev = rl_rows(root, source['sets']['D10']), rl_rows(root, source['dev'])
    groups = defaultdict(list)
    for row in train:
        groups[row['game_id']].append(row)
    if len(groups) != 512 or any(len(rows) != 10 for rows in groups.values()):
        raise ValueError('C6 expected original D10 512 x 10 roots')
    held = {row['game_id'] for row in dev}
    if set(groups) & held or {r['group_id'] for r in train} & {r['group_id'] for r in dev} or (
            {r['board_family'] for r in train} & {r['board_family'] for r in dev}):
        raise ValueError('C6 mixed historical held-out groups or families')
    chosen = [row for name in sorted(groups) for row in segmented(
        groups[name], cfg['labels']['train_roots_per_game'], f"{cfg['seed']}:{name}")]
    selected_dev = round_robin(dev, cfg['labels']['dev_roots'], cfg['seed'] + 1, games)
    seen_states = set()
    result = {'c5_dataset': cfg['c5_dataset'], 'c5_production': cfg['c5_production'], 'sets': {}}
    for name, rows in (('train', chosen), ('dev', selected_dev)):
        ids = [root_id(row) for row in rows]
        if len(set(ids)) != len(rows):
            raise ValueError('C6 duplicate trajectory root')
        states = {digest(row['position']) for row in rows}
        if seen_states & states:
            raise ValueError('C6 shared rules state across domains')
        seen_states.update(states)
        file = folder / f'{name}.jsonl'
        write_rows(file, rows)
        result['sets'][name] = {**bound(root, file), 'rows': len(rows), 'games': len({r['game_id'] for r in rows}),
                                'labels': dict(Counter('WLD'[r['target_wld'].index(1)] for r in rows))}
    preview = round_robin(chosen, cfg['labels']['probe_roots'], cfg['seed'] + 2, games)
    result['probe_ids'] = [root_id(row) for row in preview]
    _write(receipt, result)
    return result


def label_shard(root, folder, tasks, cpu, parent, cfg, deadline, budgets):
    os.sched_setaffinity(0, {cpu})
    models, portable = evaluators(root, {'H0': parent['model']})
    model, checker = models['H0'], portable['H0']
    count = 0
    for entry, jobs in tasks:
        key = entry['id']
        path = folder / f'{key}.json'
        wanted = sorted(root_id(row) for _, row in jobs)
        if path.exists():
            receipt = read(path)
            if receipt['game'] != entry['game'] or receipt['budgets'] != budgets:
                raise ValueError('C6 label shard identity changed')
            if sorted(row['id'] for row in receipt['roots']) != wanted:
                raise ValueError('C6 label shard forced a different root subset')
            count += len(receipt['roots'])
            continue
        original = read(_binding(root, entry['game']))
        log = original['log']
        positions = replay(log)
        offset = len(log['moves']) - len(original['turns'])
        output = []
        for split, row in jobs:
            state = row['position']
            ply = state['ply']
            saved = original['turns'][ply-offset]
            if (state != positions[ply] or row['board_family'] != _family(Position.from_dict(state)) or
                    saved['player'] != 'H0' or label(log['result']['winner'], state['side']) != row['target_wld']):
                raise ValueError('C6 replay disagrees with frozen rules state or outcome')
            position = Position.from_dict(state)
            static = checker.predict(observation(position, check_terminal=False))
            choices = independent_moves(state)
            if not choices:
                raise ValueError('C6 root has no legal action')
            searched = {}
            for budget in budgets:
                if time.time() >= deadline:
                    raise TimeoutError('C6 root labelling exhausted its frozen time limit')
                sr = search_turn(position, model, budget, cfg['labels']['guard_seconds'],
                                 lambda: time.time() >= deadline)
                if sr['stop_reason'] in ('time_budget', 'cancelled') or sr['nodes'] > budget:
                    raise TimeoutError(f'C6 invalid search interruption at {key}/{ply}/{budget}')
                q, kind, error = search_target(state, sr, checker)
                if tuple(sr['move']) not in choices:
                    raise ValueError('C6 search returned illegal root move')
                if budget == 768:
                    historic = saved['search']
                    if (abs(q-row['root_q']) > 1e-12 or kind != row['root_kind'] or
                            any(sr[k] != historic[k] for k in ('move','pv','completed_depth','nodes'))):
                        raise ValueError(f'C6 history budget regeneration differs at {key}/{ply}')
                searched[str(budget)] = {
                    'q': q, 'kind': kind, 'raw': sr['value'], 'bound': 'exact_at_completed_root_depth',
                    'depth': sr['completed_depth'], 'nodes': sr['nodes'], 'seconds': sr['seconds'],
                    'move': sr['move'], 'pv': sr['pv'], 'last_completed_nodes': sr['iterations'][-1]['cumulative_nodes'],
                    'stop': sr['stop_reason'], 'pv_error': error,
                }
            output.append({'id': root_id(row), 'split': split, 'game_id': key, 'group_id': row['group_id'],
                           'family': row['board_family'], 'state_sha256': digest(state), 'state': state,
                           'opening_seed': entry['opening_seed'], 'opponent': entry['opponent'],
                           'ending': entry['ending'], 'z': row['target_wld'], 'static_wld': static,
                           'v0':static[0]-static[1], 'legal': choices, 'search': searched})
        _write(path, {'game': entry['game'], 'budgets': budgets, 'roots': output})
        count += len(output)
    return count


def summary(rows):
    by_split = defaultdict(list)
    for row in rows:
        by_split[row['split']].append(row)
    fields = {}
    for split, records in by_split.items():
        comparisons = [(r['search']['768'], r['search']['6144']) for r in records]
        shifts = [abs(a['q']-b['q']) for a,b in comparisons]
        fields[split] = {'roots':len(records),'games':len({r['game_id'] for r in records}),
                         'best_move_changed':sum(a['move']!=b['move'] for a,b in comparisons),
                         'nonzero_sign_flip':sum(a['q']*b['q']<0 for a,b in comparisons),
                         'abs_delta_median':median(shifts),
                         'abs_delta_p90':quantiles(shifts,n=10)[8] if len(shifts)>1 else shifts[0],
                         'budgets':{}}
        for budget in sorted(records[0]['search'],key=int):
            values = [r['search'][budget] for r in records]
            fields[split]['budgets'][budget] = {
                'depths':dict(Counter(x['depth'] for x in values)), 'nodes':sum(x['nodes'] for x in values),
                'seconds':sum(x['seconds'] for x in values),
                'terminal_pv':sum(x['kind']=='terminal' for x in values),
                'terminal_value_mse':sum((x['q']-(r['z'][0]-r['z'][1]))**2
                                         for x,r in zip(values,records))/len(records),
                'max_pv_error':max(x['pv_error'] for x in values)}
    return fields


def generate(root, base, cfg, run, dataset, *, probe, reuse=None):
    started = time.time()
    parent = read(_binding(root, cfg['parent']))
    model_identity(root, {**parent,'model_key':'terra-h512'})
    production = read(_binding(root, cfg['c5_production']))
    games = {r['id']:r for r in read_jsonl(_binding(root, production['game_index']))}
    folder = base/'labels'/('probe' if probe else 'full')
    folder.mkdir(parents=True,exist_ok=True)
    result = folder/'result.json'
    identity = bound(root, base/'data/dataset.json')
    if result.exists():
        receipt = read(result)
        if receipt['dataset'] != identity:
            raise ValueError('C6 cached labels have another dataset')
        _binding(root, receipt['rows'])
        return receipt
    jobs = defaultdict(list)
    preview = set(dataset['probe_ids'])
    for split, ref in dataset['sets'].items():
        for row in read_jsonl(_binding(root, ref)):
            if not probe or root_id(row) in preview:
                jobs[row['game_id']].append((split,row))
    tasks = [(games[key], rows) for key,rows in sorted(jobs.items())]
    budgets = cfg['labels']['probe_budgets' if probe else 'budgets']
    if not probe:
        prior = read(base/'labels/probe/result.json') if reuse is None else read(_binding(root,reuse))
        if not prior['passed'] or (reuse is None and prior['dataset'] != identity):
            raise ValueError('C6 full labelling requires verified previous labels')
        probe_rows = {r['id']:r for r in read_jsonl(_binding(root, prior['rows']))}
        for _,entries in tasks:
            for split,row in entries:
                saved=probe_rows.get(root_id(row))
                if saved is not None and (saved['split'] != split or saved['state'] != row['position']
                                          or saved['z'] != row['target_wld']):
                    raise ValueError('C6 reused label state or split differs')
        remaining = [(game,[(split,row) for split,row in rows if root_id(row) not in probe_rows])
                     for game,rows in tasks]
    else:
        probe_rows, remaining = {}, tasks
    cpus = cfg['cpus']
    pending = [(game, rows) for game, rows in remaining if rows]
    deadline = min(run['deadline'], started + cfg['labels']['seconds'])
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        jobs = [pool.submit(label_shard,root,folder,pending[i::len(cpus)],cpu,parent,cfg,deadline,budgets)
                for i,cpu in enumerate(cpus)]
        for job in jobs:
            job.result()
    labelled = dict(probe_rows)
    for game,_ in pending:
        for row in read(folder/f"{game['id']}.json")['roots']:
            if row['id'] in labelled:
                raise ValueError('C6 duplicate labelled root')
            labelled[row['id']] = row
    ids = [root_id(row) for _,rows in tasks for _,row in rows]
    if set(ids) != set(labelled) or len(ids) != len(labelled):
        raise ValueError('C6 labelled root accounting differs')
    rows = [labelled[key] for key in ids]
    if not probe:
        rows = [{**r,'search':{key:r['search'][key] for key in map(str,budgets)}} for r in rows]
    write_rows(folder/'roots.jsonl',rows)
    report = {'passed': True,'dataset':identity,'rows':bound(root,folder/'roots.jsonl'),
              'summary': summary(rows),'wall_seconds':time.time()-started}
    _write(result,report)
    return report
