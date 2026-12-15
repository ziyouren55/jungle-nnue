"""Frozen value self-play, independent verification, and C1/C3 dataset creation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import gc
import json
import math
import os
import subprocess
import time
import uuid

from .data.development import sha256_file
from .data.grouping import GameGroups
from .data.supervision_study import committed_config
from .engine.context import observation
from .engine.game import Game
from .engine.native_misty import Misty, fen, parse_reply
from .engine.optimized_search import ALGORITHM, search
from .engine.rules import Move, Position, Rules, adjudicate
from .engine.search import MATE
from .engine.search_experiment import line_audit
from .engine.verification import independent_outcome, independent_play, replay
from .pikafish_transfer.relation_evaluator import RelationFastEvaluator
from .restart_matches import _binding, _family, _path, _write, make_openings

RULES = Rules().to_dict()
MODEL_SPEC = {'mode': 'terrain', 'hidden': 128, 'mirror': True}
MISTY_LIMITS = {'depth': 4, 'movetime': 0, 'nodes': 200000}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def bound(root, path):
    return {'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path)}


def protocol(root, path):
    cfg = committed_config(root, path)
    if cfg['schema'] != 'jungle-c3-h128-first-round-v1' or cfg['rules'] != RULES:
        raise ValueError('C3 pilot schema or rules differ')
    return cfg


def model_identity(root, cfg):
    path = _binding(root, cfg['training_verification'])
    document = read(path)
    selected = document['models'][cfg.get('model_key', 'terra-h128')]
    if (document['passed'] is not True or selected['selected_step'] != cfg['selected_steps']
            or selected['selected_model_sha256'] != cfg['model']['sha256']
            or path.parent / selected['selected_model'] != _binding(root, cfg['model'])):
        raise ValueError('C3 starting model differs from the independently verified selection')


def evaluators(root, players):
    fast, portable = {}, {}
    for name, ref in players.items():
        document = read(_binding(root, ref))
        spec = document['spec']
        if spec.get('hidden') not in (128, 512) or spec != {**MODEL_SPEC, 'hidden': spec.get('hidden')}:
            raise ValueError('rollout requires a frozen PT-Terra-H128 or H512 model')
        model = RelationFastEvaluator(document, {'kind': 'relation-v3', **spec}, document['provenance'])
        fast[name] = model
        portable[name] = model.transfer_cpu(document)
    return fast, portable


def rules_families(states):
    return {_family(Position.from_dict(state)) for state in states[9:]}


def protected_families(root, cfg):
    """All reachable saved positions of protected formal games and fixed dev rows."""
    manifest_path = _binding(root, cfg['supervised_manifest'])
    manifest = read(manifest_path)
    dev = manifest['splits']['dev']
    dev_path = _binding(root, {'path': (manifest_path.parent / dev['path']).relative_to(root).as_posix(),
                               'sha256': dev['sha256']})
    with dev_path.open(encoding='utf-8') as stream:
        protected = {row['board_family'] for row in map(json.loads, stream)}
    prior_games = 0
    for ref in cfg['previous_matches']:
        result = read(_binding(root, ref))
        if not result['complete']:
            raise ValueError('prior formal game list is incomplete')
        for item in result['games']:
            if not item['complete']:
                raise ValueError('prior formal game is incomplete')
            protected.update(rules_families(replay(read(_binding(root, item))['log'])))
            prior_games += 1
    return protected, prior_games


def opening_exclusions(root, cfg, protected):
    manifest_path = _binding(root, cfg['supervised_manifest'])
    ref = read(manifest_path)['opening_exclusion']
    path = (manifest_path.parent / ref['path']).relative_to(root).as_posix()
    excluded = read(_binding(root, {'path': path, 'sha256': ref['sha256']}))
    if excluded['public_prefix_plies'] != 8 or len(excluded['families']) != ref['rows']:
        raise ValueError('source opening exclusion inventory differs')
    return protected.union(excluded['families'])


def label(winner, side):
    if type(winner) is not int or winner not in (1, -1, 0) or type(side) is not int or side not in (1, -1):
        raise ValueError('invalid terminal result or side')
    relative = winner * side
    return [int(relative == 1), int(relative == -1), int(relative == 0)]


def search_target(state, result, portable):
    """Use the last full-window iteration and independently replay its score source."""
    depth, iterations = result['completed_depth'], result['iterations']
    if (result['algorithm'] != ALGORITHM or result['den_extension_plies'] != 0
            or depth < 1 or [item['depth'] for item in iterations] != list(range(1, depth + 1))
            or not math.isfinite(result['value'])
            or any(iterations[-1][key] != result[key] for key in ('move', 'value', 'pv'))):
        raise ValueError('root target requires a completed full-window iteration')
    error = line_audit(state, result, portable)
    leaf = state
    for move in result['pv']:
        leaf = independent_play(leaf, move)
    terminal = independent_outcome(leaf)
    value = result['value']
    if terminal is not None:
        proof = terminal['winner'] * state['side']
        if value != (MATE - len(result['pv'])) * proof:
            raise ValueError('terminal score and source differ')
        return float(proof), 'terminal', error
    if not -1 <= value <= 1:
        raise ValueError('ordinary root value lies outside the W−L scale')
    return value, 'value', error


def search_turn(position, model, nodes, guard, stop):
    enabled = gc.isenabled()
    gc.disable()
    try:
        return search(position, model, max_nodes=nodes, time_limit=guard, cancel=stop).to_dict()
    finally:
        if enabled:
            gc.enable()
        gc.collect(0)


def play_record(root, folder, task, log, models, cfg, deadline):
    game = Game.replay(log)
    turns, status = [], 'terminal'
    stop = lambda: time.time() >= deadline or (folder / 'STOP').exists()
    binary = root / cfg['native_binary']['path']
    native_path = None
    if 'Misty-D4' in task['players']:
        native_path = folder / f"{task['id']}-{uuid.uuid4().hex}-stderr.txt"
    resource = Misty(binary, native_path) if native_path is not None else nullcontext()
    with resource as engine:
        while adjudicate(game.position) is None:
            if stop():
                status = 'batch_stop'
                break
            position = game.position
            player = task['players'][0 if position.side == 1 else 1]
            if player == 'Misty-D4':
                decision = engine.choose(position, MISTY_LIMITS)
            else:
                nodes = task.get('player_nodes', {}).get(player, task['nodes'])
                decision = search_turn(position, models[player], nodes, cfg['search_seconds_guard'], stop)
                if decision['stop_reason'] in ('cancelled', 'time_budget'):
                    status = 'batch_stop' if decision['stop_reason'] == 'cancelled' else 'search_time_guard'
                    break
                if not decision['completed_depth']:
                    raise ValueError('node budget completed no root layer')
            expected = independent_play(position.to_dict(), decision['move'])
            game.push(Move(*decision['move']))
            if expected != game.position.to_dict():
                raise ValueError('independent game transition differs')
            turns.append({'player': player, 'search': decision})
    result = {'assignment': task, 'status': status, 'log': game.to_dict(), 'turns': turns}
    if native_path is not None:
        if native_path.stat().st_size:
            raise ValueError('Misty emitted stderr during a C3 evaluation')
        result['native_stderr'] = bound(root, native_path)
        result['native_handshake'] = engine.handshake
    return result


def audit_record(record, task, opening, portable):
    if record['assignment'] != task:
        raise ValueError('saved assignment differs')
    log = record['log']
    if log['initial'] != opening['initial'] or log['moves'][:len(opening['moves'])] != opening['moves']:
        raise ValueError('saved opening prefix differs')
    states = replay(log)
    if states[0]['rules'] != RULES or any(state['rules'] != RULES for state in states):
        raise ValueError('rollout rules differ')
    offset = len(opening['moves'])
    if len(record['turns']) != len(log['moves']) - offset:
        raise ValueError('turn count differs')
    if (record['status'] == 'terminal') != (log['result'] is not None):
        raise ValueError('rule terminal and engineering stop disagree')
    if 'Misty-D4' in task['players'] and 'id name MistyJungle 0.0.7' not in record['native_handshake']:
        raise ValueError('saved Misty handshake differs')
    audit = {'moves': 0, 'pv_plies': 0, 'proven_terminal_roots': 0, 'native_responses': 0, 'nodes': 0,
             'max_error': 0.0}
    for move_index, turn in enumerate(record['turns'], offset):
        state = states[move_index]
        player = task['players'][0 if state['side'] == 1 else 1]
        result = turn['search']
        if player != turn['player'] or result['move'] != log['moves'][move_index]['move']:
            raise ValueError('saved turn action differs')
        if player == 'Misty-D4':
            parsed = parse_reply(result['response_lines'], Position.from_dict(state), MISTY_LIMITS)
            expected_go = 'go depth 4 movetime 0 nodes 200000 noise 0 seed 1729'
            if (any(parsed[key] != result[key] for key in parsed) or result['request_go'] != expected_go
                    or result['request_fen'] != fen(Position.from_dict(state)) or result['reps_supplied']):
                raise ValueError('native reply differs')
            audit['native_responses'] += 1
        else:
            nodes = task.get('player_nodes', {}).get(player, task['nodes'])
            if not 0 < result['nodes'] <= nodes:
                raise ValueError('student node limit differs')
            _, kind, error = search_target(state, result, portable[player])
            audit['max_error'] = max(audit['max_error'], error)
            audit['proven_terminal_roots'] += kind == 'terminal'
            audit['pv_plies'] += len(result['pv'])
        audit['nodes'] += result['nodes']
        audit['moves'] += 1
    return audit, states


def run_lane(root, folder, tasks, openings, players, cfg, cpu, deadline):
    os.sched_setaffinity(0, {cpu})
    models, portable = evaluators(root, players)
    for task in tasks:
        path = folder / (task['id'] + '.json')
        if path.exists():
            existing = read(path)
            audit_record(existing, task, openings[task['opening']]['log'], portable)
            continue
        if time.time() >= deadline or (folder / 'STOP').exists():
            break
        opening = openings[task['opening']]['log']
        record = play_record(root, folder, task, opening, models, cfg, deadline)
        audit_record(record, task, opening, portable)
        if record['status'] != 'terminal':
            _write(path.with_suffix('.partial'), record)
            print(task['id'], record['status'], len(record['turns']), flush=True)
            break
        _write(path, record)
        print(task['id'], record['log']['result'], len(record['turns']), flush=True)


def run_schedule(root, folder, tasks, openings, players, cfg, seconds):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'schedule.json'
    schedule = {'tasks': tasks, 'players': players, 'openings': openings, 'seconds': seconds,
                'cpus': cfg['cpus'], 'rules': cfg['rules'], 'search_seconds_guard': cfg['search_seconds_guard'],
                'code': {name: sha256_file(root / name) for name in (
                    'src/jungle_nnue/c3_rollouts.py', 'src/jungle_nnue/engine/rules.py',
                    'src/jungle_nnue/engine/verification.py', 'src/jungle_nnue/engine/optimized_search.py')}}
    if receipt.exists():
        saved = read(receipt)
        if saved['schedule'] != schedule:
            raise ValueError('cannot resume a different frozen schedule')
    else:
        saved = {'schedule': schedule, 'started': time.time(), 'deadline': time.time() + seconds,
                 'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()}
        _write(receipt, saved)
    cpus = cfg['cpus']
    if not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError('a pinned CPU is unavailable')
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        jobs = [pool.submit(run_lane, root, folder, tasks[index::len(cpus)], openings, players,
                            cfg, cpu, saved['deadline']) for index, cpu in enumerate(cpus)]
        for job in jobs:
            job.result()
    _, portable = evaluators(root, players)
    records = []
    for task in tasks:
        path = folder / (task['id'] + '.json')
        if path.exists():
            record = read(path)
            if 'native_stderr' in record and _binding(root, record['native_stderr']).stat().st_size:
                raise ValueError('native stderr changed')
            audit, _ = audit_record(record, task, openings[task['opening']]['log'], portable)
            records.append({**bound(root, path), 'assignment': task, 'result': record['log']['result'],
                            'audit': audit})
    return {'games': records, 'expected': len(tasks), 'schedule_sha256': sha256_file(receipt),
            'git_head': saved['git_head'],
            'wall_seconds': time.time() - saved['started']}


def selfplay_tasks(opening_count, budgets):
    return [{'id': f'g{index:03d}-n{nodes}', 'opening': index,
             'players': ['R0', 'R0'], 'nodes': nodes}
            for nodes in budgets for index in range(opening_count)]


def smoke(root, cfg):
    model_identity(root, cfg)
    base = _path(root, cfg['output']) / 'smoke'
    if (base / 'result.json').exists():
        raise ValueError('smoke result already exists')
    protected, previous = protected_families(root, cfg)
    settings = cfg['smoke']
    openings = make_openings(settings, opening_exclusions(root, cfg, protected))
    tasks = selfplay_tasks(settings['opening_count'], settings['nodes'])
    result = run_schedule(root, base, tasks, openings['games'], {'R0': cfg['model']}, cfg, settings['seconds'])
    summaries = {}
    for nodes in settings['nodes']:
        games = [game for game in result['games'] if game['assignment']['nodes'] == nodes]
        summaries[nodes] = {'complete': len(games), 'decisive': sum(game['result']['winner'] != 0 for game in games),
                            'moves': sum(game['audit']['moves'] for game in games)}
    choice = next((nodes for nodes, counts in summaries.items()
                   if counts['complete'] >= 6 and counts['decisive'] >= 2), None)
    response = {**result, 'protected_families': len(protected), 'prior_games': previous,
                'summary': summaries, 'selected_nodes': choice}
    _write(base / 'result.json', response)
    return response


def write_rows(path, rows):
    with path.with_suffix('.part').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    path.with_suffix('.part').replace(path)


def derive(root, base, records, openings, portable, protected, settings, seed, learner='R0'):
    groups = GameGroups()
    eligible, excluded = [], []
    for item in records:
        record = read(_binding(root, item))
        task = record['assignment']
        opening = openings[task['opening']]['log']
        states = replay(record['log'])
        families = rules_families(states)
        if families & protected:
            excluded.append(task['id'])
            continue
        for family in families:
            groups.add(task['id'], family)
        eligible.append((record, states, len(opening['moves'])))
    passes = len(groups.components()) >= 2
    assignments = groups.split_assignments(seed, settings['train_fraction']) if passes else {}
    rows = {'train': [], 'dev': []}
    if passes:
        for record, states, offset in eligible:
            game = record['assignment']['id']
            component, split = assignments[game]
            winner = record['log']['result']['winner']
            for state, turn in zip(states[offset:-1], record['turns']):
                if turn['player'] != learner:
                    continue
                position = Position.from_dict(state)
                q, kind, _ = search_target(state, turn['search'], portable)
                rows[split].append({**observation(position, check_terminal=False), 'position': state,
                                    'board_family': _family(position), 'game_id': game, 'group_id': component,
                                    'target_wld': label(winner, state['side']), 'root_q': q, 'root_kind': kind,
                                    'weight': 1.0})
    families = {split: {row['board_family'] for row in items} for split, items in rows.items()}
    if families['train'] & families['dev'] or any(protected & values for values in families.values()):
        raise ValueError('C3 data isolation differs')
    splits = {}
    for split, items in rows.items():
        path = base / f'{split}.jsonl'
        write_rows(path, items)
        distinct = {(row['board_family'], row['position']['ply'], row['position']['no_capture']) for row in items}
        splits[split] = {**bound(root, path), 'rows': len(items), 'unique_roots': len(distinct),
                         'games': len({row['game_id'] for row in items}),
                         'target_wld': dict(Counter('WLD'[row['target_wld'].index(1)] for row in items))}
    decisive = sum(record['log']['result']['winner'] != 0 for record, _, _ in eligible)
    fraction = decisive / len(eligible) if eligible else 0.0
    passed = (splits['train']['unique_roots'] >= settings['minimum_train_rows']
              and splits['dev']['unique_roots'] >= settings['minimum_dev_rows']
              and fraction >= settings['minimum_decisive_fraction'])
    return {'schema': 'jungle-c3-terminal-and-search-v1', 'passed': passed, 'splits': splits,
            'collisions': excluded, 'eligible_games': len(eligible), 'decisive_games': decisive,
            'decisive_fraction': fraction, 'grouping': groups.report()}


def collect(root, cfg):
    base = _path(root, cfg['output'])
    if (base / 'production/dataset.json').exists():
        raise ValueError('C3 dataset already exists')
    model_identity(root, cfg)
    smoke_path = base / 'smoke/result.json'
    pilot = read(smoke_path)
    nodes = pilot['selected_nodes']
    if nodes is None:
        raise ValueError('no search budget passed smoke')
    protected, _ = protected_families(root, cfg)
    for item in pilot['games']:
        protected.update(rules_families(replay(read(_binding(root, item))['log'])))
    settings = cfg['production']
    openings = make_openings(settings, opening_exclusions(root, cfg, protected))
    tasks = selfplay_tasks(settings['opening_count'], [nodes])
    folder = base / 'production'
    result = run_schedule(root, folder, tasks, openings['games'], {'R0': cfg['model']}, cfg, settings['seconds'])
    bytes_used = sum(path.stat().st_size for path in folder.glob('*.json'))
    if bytes_used > settings['max_artifact_bytes']:
        raise ValueError('production disk budget exceeded')
    _, models = evaluators(root, {'R0': cfg['model']})
    response = derive(root, folder, result['games'], openings['games'], models['R0'],
                      protected, settings, cfg['seed'])
    _write(folder / 'result.json', {**result, 'smoke': bound(root, smoke_path), 'bytes': bytes_used})
    _write(folder / 'dataset.json', {**response, 'rollouts': bound(root, folder / 'result.json')})
    return response
