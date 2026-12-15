"""Frozen independent C5 self-play, staged supply checks, and resume."""
from collections import Counter, defaultdict
import subprocess
import time

from .c3_expansion import rollout_inventory
from .c3_rollouts import bound, model_identity, read, rules_families, run_schedule, write_rows
from .c3a_e0 import prior_rollout_families
from .c4_evaluation import records_with_recovery, test_openings
from .data.grouping import GameGroups
from .engine.rules import Position
from .engine.verification import replay
from .restart_matches import _binding, _family, _write, make_openings


def run_receipt(root, base, cfg, config):
    base.mkdir(parents=True, exist_ok=True)
    receipt = base / 'run.json'
    identity = bound(root, config)
    if receipt.exists():
        result = read(receipt)
        if result['config'] != identity:
            raise ValueError('C5 run configuration differs')
        return result
    started = time.time()
    result = {'config': identity, 'started': started, 'deadline': started + cfg['wall_seconds'],
              'initial_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root,
                                                          text=True).strip()}
    _write(receipt, result)
    return result


def input_inventory(root, base, cfg):
    parent = read(_binding(root, cfg['parent']))
    model_identity(root, {**parent, 'model_key': 'terra-h512'})
    actors = {'H0': parent['model'], **parent['opponents']}
    for ref in actors.values():
        _binding(root, ref)
    parent = {**parent, 'cpus': cfg['cpus']}
    refs = {key: cfg[key] for key in ('parent', 'c4_config', 'c4_evaluation')}
    output = base / 'production'
    output.mkdir(exist_ok=True)
    receipt = output / 'input.json'
    if receipt.exists():
        source = read(receipt)
        if source['inputs'] != refs or source['actors'] != actors:
            raise ValueError('C5 source references differ')
        return parent, actors, read(_binding(root, source['openings'])), set(
            read(_binding(root, source['protected']))['families'])
    c4 = read(_binding(root, cfg['c4_config']))
    if c4['parent'] != cfg['parent']:
        raise ValueError('C5 and C4 require identical supervised ancestry')
    protected, _ = test_openings(root, parent, c4)
    recent, count = prior_rollout_families(root, [cfg['c4_evaluation']])
    protected.update(recent)
    openings = make_openings(cfg['production'], protected)
    _write(output / 'openings.json', openings)
    _write(output / 'protected.json', {'families': sorted(protected)})
    _write(receipt, {'inputs': refs, 'actors': actors, 'families': len(protected),
                     'c4_games': count, 'openings': bound(root, output / 'openings.json'),
                     'protected': bound(root, output / 'protected.json')})
    return parent, actors, openings, protected


def run_shard(root, base, cfg, plan, parent, actors, openings, number):
    settings = cfg['production']
    size = settings['shard_games']
    begin = size * number
    folder = base / 'production' / f'shard-{number:02d}'
    path = folder / 'result.json'
    shard = openings['games'][begin:begin + size]
    task_settings = {**settings, 'opening_count': size,
                     'opponent_games': {'H0': size // 2, 'H128': size // 4, 'Pure512': size // 4}}
    tasks = rollout_inventory(task_settings, cfg['seed'] + number)
    for task in tasks:
        task['id'] = f'c5-g{begin + task["opening"]:04d}'
    if path.exists():
        result = read(path)
        if result['passed'] and {r['assignment']['id'] for r in result['games']} == {t['id'] for t in tasks}:
            return result
    if time.time() + settings['seconds'] + settings['recovery_seconds'] > plan['deadline']:
        raise TimeoutError('C5 remaining wall budget is shorter than the shard allowance')
    result = records_with_recovery(root, folder, tasks, shard, actors, parent, settings)
    result['passed'] = len(result['games']) == len(tasks)
    _write(path, result)
    return result


def collect_games(root, records, openings, protected):
    assignment = {entry['assignment']['id']: entry for entry in records}
    if len(assignment) != len(records):
        raise ValueError('C5 game IDs must be unique')
    groups = GameGroups()
    games = []
    for name, item in sorted(assignment.items()):
        task = item['assignment']
        game = read(_binding(root, item))
        if game['status'] != 'terminal' or game['log']['result'] != item['result']:
            raise ValueError('C5 collection must use verified rule outcomes')
        states = replay(game['log'])
        seed_slot = int(name.removeprefix('c5-g'))
        opening = openings['games'][seed_slot]
        if opening['log']['moves'] != game['log']['moves'][:len(opening['log']['moves'])]:
            raise ValueError('C5 opening identity disagrees')
        families = rules_families(states)
        overlap = bool(families & protected)
        if not overlap:
            for family in sorted(families):
                groups.add(name, family)
        offset = len(opening['log']['moves'])
        candidates = Counter()
        unique = set()
        for state, turn in zip(states[offset:-1], game['turns']):
            if turn['player'] == 'H0':
                candidates['all'] += 1
                unique.add(_family(Position.from_dict(state)))
        games.append({'id': name, 'opening_seed': opening['seed'], 'opponent': task['opponent'],
                      'h0_color': 1 if task['swap'] == 0 else -1, 'ending': item['result'],
                      'post_opening_plies': item['audit']['moves'], 'roots': candidates['all'],
                      'board_families': len(unique), 'protected_overlap': overlap, 'game': item})
    return games, groups


def supply(games):
    groups = defaultdict(list)
    for game in games:
        if not game['protected_overlap']:
            groups[game['opponent']].append(game)
    output = {}
    for key, values in groups.items():
        output[key] = {'games': len(values), 'draws': sum(row['ending']['winner'] == 0 for row in values),
                       'roots': sum(row['roots'] for row in values),
                       'board_family_thresholds': {str(n): sum(row['board_families'] >= n for row in values)
                                                   for n in (10, 20, 40)},
                       'per_color': dict(Counter(row['h0_color'] for row in values))}
    return output


def production(root, base, cfg, run, *, pilot_only):
    started = time.time()
    parent, actors, openings, protected = input_inventory(root, base, cfg)
    settings = cfg['production']
    output = base / 'production'
    pilot = run_shard(root, base, cfg, run, parent, actors, openings, 0)
    probe, groups = collect_games(root, pilot['games'], openings, protected)
    pilot_receipt = output / 'pilot.json'
    if pilot_receipt.exists():
        decision = read(pilot_receipt)
    else:
        projection = (pilot['wall_seconds'] / max(1, len(probe))) * settings['opening_count']
        complete = pilot['passed'] and len(groups.components()) >= 2
        safer = settings['projection_factor'] * projection
        target = settings['opening_count'] if (
            safer <= settings['maximum_collection_seconds']
            and time.time() + safer + 7200 <= run['deadline']) else settings['minimum_count']
        decision = {'passed': complete, 'games': len(probe), 'supply': supply(probe),
                    'eligible_games': sum(not game['protected_overlap'] for game in probe),
                    'maximum_component_games': groups.report()['largest_component_games'] if groups.game_rows else 0,
                    'pilot_wall_seconds': pilot['wall_seconds'], 'projected_1280_seconds': projection,
                    'projection_with_margin': safer, 'target_games': target,
                    'shard': bound(root, output / 'shard-00/result.json')}
        _write(pilot_receipt, decision)
        write_rows(output / 'pilot-games.jsonl', probe)
    if pilot_only or not decision['passed']:
        return decision
    all_records = list(pilot['games'])
    refs = [decision['shard']]
    for number in range(1, decision['target_games'] // settings['shard_games']):
        shard = run_shard(root, base, cfg, run, parent, actors, openings, number)
        refs.append(bound(root, output / f'shard-{number:02d}/result.json'))
        all_records.extend(shard['games'])
        print('C5 collection', len(all_records), '/', decision['target_games'], flush=True)
        if not shard['passed']:
            break
    games, groups = collect_games(root, all_records, openings, protected)
    connected = groups.components()
    write_rows(output / 'games.jsonl', games)
    report = {'passed': len(games) == decision['target_games'], 'expected': decision['target_games'],
              'games': len(games), 'supply': supply(games), 'shards': refs,
              'eligible': sum(not game['protected_overlap'] for game in games),
              'protected_overlaps': sum(game['protected_overlap'] for game in games),
              'groups': {group: list(ids) for group, ids in connected.items()},
              'grouping': groups.report(), 'game_index': bound(root, output / 'games.jsonl'),
              'seconds_this_attempt': time.time() - started}
    _write(output / 'result.json', report)
    return report
