"""Replay the historical H512 pool and compare fixed-budget search on shared roots."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import random
import time

from .c3_rollouts import (audit_record, bound, evaluators, label, model_identity, read, search_target,
                          search_turn, write_rows)
from .c3_training import batches, read_jsonl, rl_rows
from .data.c4_sampling import LABELS, candidates, exposure, strata
from .engine.context import observation
from .engine.rules import Position
from .engine.verification import digest, independent_moves, independent_outcome, independent_play
from .restart_matches import _binding, _family, _write


def read_parent(root, cfg):
    parent = read(_binding(root, cfg['parent']))
    model_identity(root, {**parent, 'model_key': 'terra-h512'})
    return parent


def legacy_plan(root, cfg, parent, rows):
    baseline = read(_binding(root, cfg['legacy_arm']))
    plan = batches(rows, parent['training'], parent['seed'], False)
    if hashlib.sha256(plan.numpy().tobytes()).hexdigest() != baseline['binding']['sample_plan_sha256']:
        raise ValueError('historical self-play sampler differs')
    return plan


def inspect_games(root, bindings, cases, deadline, cpu):
    os.sched_setaffinity(0, {cpu})
    _, portable = evaluators(root, bindings)
    all_games = {}
    for item, opening in cases:
        if time.monotonic() >= deadline:
            raise TimeoutError('C4 historical replay deadline reached')
        record = read(_binding(root, item))
        task = item['assignment']
        if record['status'] != 'terminal' or record['log']['result'] != item['result']:
            raise ValueError('C4 source game is not a confirmed rules result')
        audit, states = audit_record(record, task, opening['log'], portable)
        if audit != item['audit']:
            raise ValueError('C4 source replay differs from the recorded verification')
        offset = len(opening['log']['moves'])
        learner = {}
        families = set()
        for state, turn in zip(states[offset:-1], record['turns']):
            if turn['player'] == 'H0':
                action = turn['search']
                learner[state['ply']] = {'state': state, 'family': _family(Position.from_dict(state)),
                                         'value': action['value'], 'depth': action['completed_depth'],
                                         'move': action['move'], 'pv': action['pv']}
        for state in states[9:]:
            families.add(_family(Position.from_dict(state)))
        all_games[task['id']] = {'opponent': task['opponent'], 'opening_seed': opening['seed'],
                                'ending': item['result'], 'path': item['path'], 'sha256': item['sha256'],
                                'plies': states[-1]['ply'], 'max_no_capture': max(s['no_capture'] for s in states),
                                'families': families, 'learner': learner, 'task': task}
    return all_games


def annotate(rows, games):
    roots = []
    observed = set()
    for row in rows:
        game_id = row['game_id']
        game = games[game_id]
        state = row['position']
        ply = state['ply']
        source = game['learner'][ply]
        outcome = game['ending']['winner']
        wanted_q = max(-1.0, min(1.0, source['value']))
        wanted = label(outcome, state['side'])
        if (state != source['state'] or row['board_family'] != source['family']
                or row['target_wld'] != wanted or row['root_q'] != wanted_q
                or (game_id, ply) in observed):
            raise ValueError('logged H0 root, target or perspective differs')
        observed.add((game_id, ply))
        occupied = sum(piece != 0 for piece in state['board'])
        phase = 'early' if ply < 50 else 'late' if occupied <= 8 else 'middle'
        roots.append({'id': f'{game_id}:{ply}', 'game': game_id, 'opening_seed': game['opening_seed'],
                      'opponent': game['opponent'], 'label': LABELS[wanted.index(1)], 'ply': ply,
                      'side': state['side'], 'phase': phase, 'family': source['family'],
                      'state_sha256': digest(state), 'no_capture': state['no_capture'], 'group': row['group_id'],
                      'tactical': abs(source['value']) > 1, 'q768': row['root_q'], 'kind': row['root_kind'],
                      'depth768': source['depth'], 'move768': source['move'], 'pv768': source['pv']})
    return roots


def audit(root, cfg, folder):
    started = time.monotonic()
    if (folder / 'audit.json').is_file():
        return read(folder / 'audit.json')
    parent = read_parent(root, cfg)
    data = read(_binding(root, cfg['dataset']))
    source = read(_binding(root, data['rollouts']))
    path = Path(data['rollouts']['path']).parent / 'schedule.json'
    schedule = read(_binding(root, {'path': path.as_posix(), 'sha256': source['schedule_sha256']}))['schedule']
    records = {row['assignment']['id']: row for row in source['games']}
    if len(records) != 160 or set(records) != {task['id'] for task in schedule['tasks']} or data['collisions']:
        raise ValueError('C4 source game inventory changed')
    cases = [(records[task['id']], schedule['openings'][task['opening']]) for task in schedule['tasks']]
    games = {}
    cpus = cfg['cpus']
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        jobs = [pool.submit(inspect_games, root, schedule['players'], cases[i::len(cpus)],
                            started + cfg['audit_seconds'], cpu) for i, cpu in enumerate(cpus)]
        for job in jobs:
            games.update(job.result())
    rows = {split: rl_rows(root, ref) for split, ref in data['splits'].items()}
    indexes = {split: annotate(values, games) for split, values in rows.items()}
    partitions = {split: {row['game'] for row in index} for split, index in indexes.items()}
    if partitions['train'] & partitions['dev'] or partitions['train'] | partitions['dev'] != set(games):
        raise ValueError('C4 game split overlap or coverage mismatch')
    families = {split: set().union(*(games[game]['families'] for game in ids)) for split, ids in partitions.items()}
    if families['train'] & families['dev']:
        raise ValueError('C4 split crosses a historical game family')
    from .c3_expansion import prior_protection
    protected, _ = prior_protection(root, parent)
    from .c3a_e0 import prior_rollout_families
    e0, _ = prior_rollout_families(root, [cfg['e0_result']])
    if (families['train'] | families['dev']) & (protected | e0):
        raise ValueError('C4 source overlaps a protected development or evaluation state')
    for split, index in indexes.items():
        if len(index) != sum(len(games[key]['learner']) for key in partitions[split]):
            raise ValueError('C4 split misses an H0 decision root')
    train = indexes['train']
    plan = legacy_plan(root, cfg, parent, rows['train']).tolist()
    keep = candidates(train, cfg['sampler']['min_gap_plies'])
    result = {'passed': True, 'dataset': cfg['dataset'], 'legacy_arm': cfg['legacy_arm'],
              'roots': len(train), 'unique_states': len({row['state_sha256'] for row in train}),
              'unique_families': len({row['family'] for row in train}),
              'within_game_unique_families': len({(row['game'], row['family']) for row in train}),
              'groups': len({row['group'] for row in train}), 'eligible': len(keep),
              'eligible_wld': dict(Counter(train[i]['label'] for i in keep)),
              'legacy': exposure(train, plan), 'splits': {}}
    for split, index in indexes.items():
        names = partitions[split]
        counts = Counter(row['game'] for row in index)
        by_stratum = Counter('/'.join(map(str, (*strata(row), row['label']))) for row in index)
        result['splits'][split] = {'games': len(names), 'roots': len(index),
                                  'roots_per_game_sorted': sorted(counts.values()), 'strata': dict(by_stratum),
                                  'endings': dict(Counter(games[key]['ending']['reason'] for key in names)),
                                  'draws': sum(not games[key]['ending']['winner'] for key in names)}
        write_rows(folder / f'{split}-roots.jsonl', index)
        result[f'{split}_index'] = bound(root, folder / f'{split}-roots.jsonl')
    write_rows(folder / 'games.jsonl', [{k: v for k, v in games[key].items() if k not in ('families', 'learner')}
                                       for key in sorted(games)])
    _write(folder / 'legacy-plan.json', {'indices': plan})
    result['seconds'] = time.monotonic() - started
    _write(folder / 'audit.json', result)
    return result


def sample_roots(roots, settings, seed):
    rng = random.Random(seed)
    bins = defaultdict(list)
    for index, root in enumerate(roots):
        bins[strata(root), root['label'], min(3, int((root['q768'] + 1) * 2))].append(index)
    for queue in bins.values():
        rng.shuffle(queue)
    groups = list(bins)
    rng.shuffle(groups)
    games, seen, selected = Counter(), set(), []
    while groups and len(selected) < settings['roots']:
        for group in groups.copy():
            queue = bins[group]
            while queue:
                index = queue.pop()
                row = roots[index]
                if row['state_sha256'] not in seen and games[row['game']] < settings['max_per_game']:
                    seen.add(row['state_sha256'])
                    games[row['game']] += 1
                    selected.append(index)
                    break
            if not queue:
                groups.remove(group)
            if len(selected) == settings['roots']:
                break
    if len(selected) != settings['roots']:
        raise ValueError('insufficient independent C4 search roots')
    return selected


def tactical_oracle(state):
    """Check immediate wins and moves allowing the other side an immediate win."""
    wins, safe, failures = [], [], []
    for move in independent_moves(state):
        after = independent_play(state, move)
        end = independent_outcome(after)
        if end and end['winner'] == state['side']:
            wins.append(move)
        if end:
            safe.append(move)
            continue
        den = 3 if after['side'] == 1 else 59
        if any(target == den for _, target in independent_moves(after)):
            failures.append(move)
        else:
            safe.append(move)
    if wins:
        return {'type': 'immediate_win', 'acceptable': [list(move) for move in wins]}
    if safe and failures:
        return {'type': 'avoid_immediate_den_loss', 'acceptable': [list(move) for move in safe]}
    return None


def search_lane(root, parent, tasks, settings, cpu, deadline):
    os.sched_setaffinity(0, {cpu})
    fast, portable = evaluators(root, {'H0': parent['model']})
    output = []
    for item, state in tasks:
        oracle = tactical_oracle(state)
        position = Position.from_dict(state)
        w, l, _ = portable['H0'].predict(observation(position, check_terminal=False))
        probes = {}
        for budget in settings['budgets']:
            decision = search_turn(position, fast['H0'], budget, settings['guard'],
                                   lambda: time.monotonic() >= deadline)
            if decision['stop_reason'] in ('time_budget', 'cancelled'):
                raise TimeoutError(f'C4 search guard reached at {item["id"]}/{budget}')
            q, kind, error = search_target(state, decision, portable['H0'])
            probes[str(budget)] = {**decision, 'q': q, 'q_source': kind, 'portable_error': error,
                                   'oracle_passed': None if oracle is None else
                                   decision['move'] in oracle['acceptable']}
        old = probes['768']
        if (old['move'] != item['move768'] or old['completed_depth'] != item['depth768']
                or old['q_source'] != item['kind'] or abs(old['q'] - item['q768']) > 1e-12):
            raise ValueError('768-node historical decision failed to reproduce')
        output.append({'root': item, 'static_v': w - l, 'oracle': oracle, 'budgets': probes})
    return output


def search_study(root, cfg, folder, evidence):
    started = time.monotonic()
    parent = read_parent(root, cfg)
    train = list(read_jsonl(_binding(root, evidence['train_index'])))
    rows = rl_rows(root, read(_binding(root, cfg['dataset']))['splits']['train'])
    selected = sample_roots(train, cfg['search'], parent['seed'])
    tasks = [(train[i], rows[i]['position']) for i in selected]
    _write(folder / 'selection.json', {'audit': bound(root, folder.parent / 'audit/audit.json'),
                                        'search': cfg['search'], 'roots': [index['id'] for index, _ in tasks]})
    cpus = cfg['cpus']
    results = []
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        jobs = [pool.submit(search_lane, root, parent, tasks[i::len(cpus)], cfg['search'],
                            cpu, started + cfg['search']['seconds']) for i, cpu in enumerate(cpus)]
        for job in jobs:
            results.extend(job.result())
    results.sort(key=lambda item: item['root']['id'])
    write_rows(folder / 'roots.jsonl', results)
    summary = {}
    oracle_count = sum(item['oracle'] is not None for item in results)
    for budget in map(str, cfg['search']['budgets']):
        probes = [item['budgets'][budget] for item in results]
        summary[budget] = {'depths': dict(Counter(probe['completed_depth'] for probe in probes)),
                           'same_move_as_768': sum(probe['move'] == row['budgets']['768']['move']
                                                   for row, probe in zip(results, probes)),
                           'mean_abs_q_change': sum(abs(probe['q'] - row['root']['q768'])
                                                    for row, probe in zip(results, probes)) / len(results),
                           'oracle_passes': sum(probe['oracle_passed'] is True for probe in probes),
                           'oracle_repairs_vs_768': sum(probe['oracle_passed'] is True and
                                                        row['budgets']['768']['oracle_passed'] is False
                                                        for row, probe in zip(results, probes)),
                           'oracle_regressions_vs_768': sum(probe['oracle_passed'] is False and
                                                            row['budgets']['768']['oracle_passed'] is True
                                                            for row, probe in zip(results, probes)),
                           'cpu_seconds': sum(probe['seconds'] for probe in probes)}
    report = {'passed': True, 'roots': len(results), 'games': len({row['root']['game'] for row in results}),
              'oracle_roots': oracle_count, 'budgets': summary,
              'seconds': time.monotonic() - started, 'records': bound(root, folder / 'roots.jsonl')}
    _write(folder / 'result.json', report)
    return report
