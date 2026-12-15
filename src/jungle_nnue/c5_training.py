"""Extract C5 density arms from verified self-play and match the C3A treatment."""
from collections import Counter
import subprocess
import time

import torch

from .c3_rollouts import MODEL_SPEC, bound, evaluators, label, read, search_target, write_rows
from .c3_training import batches, read_jsonl, rl_rows, starting_weights, supervised_rows
from .c4_training import hash_plan, one_arm
from .data.c5_experience import batch_stream, representative_order, select_games, split_components
from .engine.context import observation
from .engine.rules import Position
from .engine.verification import replay
from .pikafish_transfer.relation_model import tensors
from .restart_matches import _binding, _family, _write

CHECKPOINTS = (0, 32, 64, 128, 256, 512)
GRADIENT_STEPS = (1, 32, 64, 128, 256, 512)
REFERENCES = ('H0', 'B00', 'S-80')


def h0_rows(record, opening, group, model):
    states = replay(record['log'])
    offset = len(opening['log']['moves'])
    if record['log']['moves'][:offset] != opening['log']['moves']:
        raise ValueError('C5 root prefix changed')
    identifier = record['assignment']['id']
    winner = record['log']['result']['winner']
    rows = []
    for state, turn in zip(states[offset:-1], record['turns']):
        if turn['player'] != 'H0':
            continue
        position = Position.from_dict(state)
        q, kind, _ = search_target(state, turn['search'], model)
        rows.append({**observation(position, check_terminal=False), 'position': state,
                     'board_family': _family(position), 'game_id': identifier, 'group_id': group,
                     'target_wld': label(winner, state['side']), 'root_q': q, 'root_kind': kind, 'weight': 1.0})
    return rows


def inventory(root, base, cfg, parent, production):
    folder = base / 'data'
    folder.mkdir(exist_ok=True)
    receipt = folder / 'dataset.json'
    identity = bound(root, base / 'production/result.json')
    if receipt.exists():
        result = read(receipt)
        if result['source'] != identity:
            raise ValueError('C5 completed dataset has a different game list')
        return result
    source = [game for game in read_jsonl(_binding(root, production['game_index'])) if not game['protected_overlap']]
    assignment = split_components(source, production['groups'], 1 - cfg['production']['train_fraction'], cfg['seed'])
    train = [game for game in source if assignment[game['id']][1] == 'train']
    selected = select_games(train, cfg['seed'])
    by_game = {}
    for arm, names in selected.items():
        want = int(arm.split('-')[0][1:])
        for name in names:
            by_game[name] = max(want, by_game.get(name, 0))
    inputs = read(base / 'production/input.json')
    openings = read(_binding(root, inputs['openings']))['games']
    _, portable = evaluators(root, {'H0': parent['model']})
    held_out = []
    representatives = {}
    for game in source:
        name = game['id']
        group, split = assignment[name]
        if split == 'dev' or name in by_game:
            record = read(_binding(root, game['game']))
            opening = openings[int(name.removeprefix('c5-g'))]
            rows = h0_rows(record, opening, group, portable['H0'])
            if len(rows) != game['roots'] or len({row['board_family'] for row in rows}) != game['board_families']:
                raise ValueError('C5 root inventory differs from audited rollout')
            if split == 'dev':
                held_out.extend(rows)
            else:
                representatives[name] = representative_order(rows, by_game[name], f"{cfg['seed']}:{name}")
    result = {'passed': True, 'source': identity, 'train_games': len(train),
              'dev_games': len(source) - len(train), 'sets': {}, 'selected_games': selected}
    held_families = {row['board_family'] for row in held_out}
    dev_path = folder / 'dev.jsonl'
    write_rows(dev_path, held_out)
    result['dev'] = {**bound(root, dev_path), 'rows': len(held_out)}
    _write(folder / 'assignment.json', assignment)
    result['assignment'] = bound(root, folder / 'assignment.json')
    for name, ids in selected.items():
        n = int(name.split('-')[0][1:])
        rows = [row for game in ids for row in representatives[game][:n]]
        if len(rows) != len(ids) * n or any(row['board_family'] in held_families for row in rows):
            raise ValueError('C5 density pool missing a root or reaching its held-out families')
        target = folder / f'{name}.jsonl'
        write_rows(target, rows)
        game_set = set(ids)
        result['sets'][name] = {**bound(root, target), 'rows': len(rows), 'games': len(ids), 'roots_per_game': n,
                                'groups': len({row['group_id'] for row in rows}),
                                'opponents': dict(Counter(g['opponent'] for g in train if g['id'] in game_set))}
    _write(receipt, result)
    return result


def prepare(root, base, cfg, run, configuration):
    production = read(base / 'production/result.json')
    if not production['passed']:
        raise ValueError('C5 training requires a verified complete collection')
    parent = read(_binding(root, cfg['parent']))
    c4 = read(_binding(root, cfg['c4_config']))
    baseline = read(_binding(root, cfg['c4_training']))
    if not baseline['passed'] or baseline['h0'] != parent['model'] or not baseline['reproduced_historical_c3a']:
        raise ValueError('C5 baseline differs from C4 verified controls')
    for name in REFERENCES[1:]:
        _binding(root, baseline['arms'][name]['model'])
        _binding(root, baseline['arms'][name]['result'])
    dataset = inventory(root, base, cfg, parent, production)
    folder = base / 'training'
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(parent['training']['torch_threads'])
    torch.use_deterministic_algorithms(True)
    teacher, teacher_dev, control_ids = supervised_rows(root, parent)
    old_control = read(_binding(root, c4['legacy_run']))
    if control_ids != old_control['supervised_row_ids']:
        raise ValueError('C5 changed the historical teacher subpool')
    settings = parent['training']
    anchor = batches(teacher, {**settings, 'domain_batch': settings['anchor_batch']},
                     parent['seed'] + 1, True)
    c4_sampler = read(_binding(root, baseline['sampler']))
    if hash_plan(anchor) != c4_sampler['hashes']['anchor']:
        raise ValueError('C5 changed the reference teacher-anchor stream')
    legacy_wld = c4_sampler['reports']['legacy']['wld']
    pool_rows = {}
    plans = {}
    exposure = {}
    for name, entry in dataset['sets'].items():
        rows = rl_rows(root, entry)
        matrix, exposure[name] = batch_stream(rows, legacy_wld, settings['steps'], settings['batch_size'],
                                              cfg['seed'])
        plans[name] = torch.tensor(matrix, dtype=torch.long)
        pool_rows[name] = rows
    _write(folder / 'sampler.json', {'dataset': bound(root, base / 'data/dataset.json'),
                                    'hashes': {name: hash_plan(plan) for name, plan in plans.items()},
                                    'anchor_sha256': hash_plan(anchor), 'exposure': exposure,
                                    'indices': {name: plan.tolist() for name, plan in plans.items()}})
    print('C5 density arms', {name: (d['retained_games'], d['retained_roots'], d['max_exposure'])
                             for name, d in exposure.items()}, flush=True)
    spec = {**MODEL_SPEC, 'hidden': 512}
    dev = rl_rows(root, dataset['dev'])
    dev_inputs = tensors(dev, spec)
    qdev = torch.tensor([row['root_q'] for row in dev])
    teacher_input = tensors(teacher, spec)
    teacher_dev_input = tensors(teacher_dev, spec)
    teacher_groups = [row['group_id'] for row in teacher_dev]
    initial, start_sha = starting_weights(root, parent)
    identity = {'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                'cfg': bound(root, configuration), 'root': parent['model'], 'initial_weights_sha256': start_sha,
                'dataset': bound(root, base / 'data/dataset.json'), 'sampler': bound(root, folder / 'sampler.json'),
                'torch': str(torch.__version__)}
    train_receipt = folder / 'run.json'
    if train_receipt.exists():
        trainer = read(train_receipt)
        if trainer['binding'] != identity:
            raise ValueError('C5 train resume inputs differ')
    else:
        trainer = {'binding': identity, 'deadline': min(run['deadline'], time.time() + 1800)}
        _write(train_receipt, trainer)
    players = {'H0': parent['model'], **{name: baseline['arms'][name]['model'] for name in REFERENCES[1:]}}
    arms = {}
    for name, rows in pool_rows.items():
        data = (tensors(rows, spec), torch.tensor([row['root_q'] for row in rows]), teacher_input, dev_inputs,
                qdev, teacher_dev_input, teacher_groups, dev[:32])
        arm = one_arm(root, folder / name, name, parent,
                      {**identity, 'condition': name, 'sampling': name, 'anchor_beta': 0.15}, initial, data,
                      {name: plans[name], 'anchor': anchor}, trainer['deadline'],
                      recipe=(name, 0.15), checkpoints=CHECKPOINTS, gradient_steps=GRADIENT_STEPS)
        players[name] = arm['model']
        arms[name] = {'model': arm['model'], 'last': arm['curve'][-1],
                      'result': bound(root, folder / name / 'result.json')}
    report = {'passed': True, 'players': players, 'arms': arms, 'sampler': identity['sampler']}
    _write(folder / 'result.json', report)
    return report
