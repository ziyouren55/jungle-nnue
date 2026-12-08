"""Verified matches for the WSL pure and mixed PT value experiments."""

import json
from pathlib import Path
import time

from .data.development import sha256_file
from .data.supervision_study import committed_config
from .engine.context import observation
from .engine.relation_misty import TIERS
from .engine.search_experiment import identity
from .leaf_transfer_matches import audit_game, game_metrics, play_game
from .pikafish_transfer.relation_evaluator import RelationFastEvaluator
from .pikafish_transfer.relation_inference import RelationCPU
from .restart_matches import _binding, _write, inventory, summarize

DIRECT_SCHEMA = 'jungle-wsl-pt-direct-v1'
MISTY_SCHEMA = 'jungle-wsl-pt-misty-v1'
ARCHITECTURES = {'terra-h128': ('terrain', 128), 'terra-h512': ('terrain', 512),
                 'dedup-h512': ('dedup', 512)}
CONDITIONS = ('brainking', 'mixed')
SEARCH = {'max_depth': 2, 'max_nodes': 250000, 'time_limit': 5.0}
TIMED_SEARCH = {'max_depth': 64, 'max_nodes': 2000000, 'time_limit': 1.0}
TERRA_H512_FOLLOWUP = 'terra-h512-followup'


def names(architecture):
    return [f'{condition}-{architecture}' for condition in CONDITIONS]


def load_models(root, cfg):
    models, portable = {}, {}
    for name, item in cfg['players'].items():
        spec = item['spec']
        match = next((architecture for architecture in ARCHITECTURES if name in names(architecture)), None)
        if match is None:
            raise ValueError('Unknown WSL match model: ' + name)
        mode, hidden = ARCHITECTURES[match]
        if spec != {'hidden': hidden, 'mode': mode, 'mirror': True}:
            raise ValueError('WSL match model specification differs: ' + name)
        candidate = RelationCPU.load(_binding(root, item), item['sha256'])
        models[name] = RelationFastEvaluator(candidate.document, {'kind': 'relation-v3', **spec}, item['binding'])
        portable[name] = candidate
    return models, portable


def load_openings(root, cfg):
    source = json.loads(_binding(root, cfg['openings']).read_text(encoding='utf-8'))
    count = 4 if cfg.get('comparison') == TERRA_H512_FOLLOWUP else 2
    if (len(source['games']) != count or source['public_prefix_plies'] != 8
            or any(len(game['log']['moves']) != 16 for game in source['games'])):
        raise ValueError('WSL match opening set differs.')
    indices = cfg['opening_indices']
    selections = [[index] for index in range(count)] + [list(range(count))]
    if indices not in selections or len(indices) != cfg['opening_count']:
        raise ValueError('Unexpected WSL opening assignment.')
    return {**source, 'games': [source['games'][index] for index in indices]}


def validate_misty(cfg):
    architecture = cfg['architecture']
    players = names(architecture) if architecture in ARCHITECTURES else []
    followup = cfg.get('comparison') == TERRA_H512_FOLLOWUP
    tiers = {name: TIERS[name] for name in ('Misty-D4', 'Misty-T100')} if followup else TIERS
    count = 4 if followup else 2
    if (not players or cfg['opening_indices'] not in [[index] for index in range(count)]
            or cfg['opening_count'] != 1
            or list(cfg['players']) != players
            or cfg['students'] != {name: {'model': name, 'search': 'optimized', 'limits': TIMED_SEARCH} for name in players}
            or cfg['tiers'] != tiers or cfg['match_seconds'] != 3600 or cfg['max_nodes'] != 1000000000
            or cfg['artifact_bytes'] != 100000000 or cfg['probe_seconds'] != 120
            or cfg['verification_seconds'] != 600 or cfg['seed'] != 1729 or cfg['noise'] != 0
            or type(cfg.get('student_gc_outside_search', False)) is not bool
            or (followup and (architecture != 'terra-h512' or not cfg.get('student_gc_outside_search')))):
        raise ValueError('WSL Misty lane differs from the predeclared matchup or budgets.')


def direct(root, protocol):
    cfg = committed_config(root, protocol)
    followup = cfg.get('comparison') == TERRA_H512_FOLLOWUP
    architectures = ('terra-h512',) if followup else ARCHITECTURES
    pairs = [list(reversed(names(architecture))) for architecture in architectures]
    indices = [0, 1, 2, 3] if followup else [0, 1]
    if (cfg['schema'] != DIRECT_SCHEMA or cfg['pairs'] != pairs or cfg['opening_indices'] != indices
            or set(cfg['players']) != {name for pair in pairs for name in pair}
            or cfg['search'] != SEARCH or cfg['match_seconds'] != 1800 or cfg['max_nodes'] != 30000000):
        raise ValueError('Unexpected WSL direct matchup or budget.')
    opening_set = load_openings(root, cfg)
    models, portable = load_models(root, cfg)
    output = root / cfg['output']
    output.mkdir(parents=True, exist_ok=False)
    _write(output / 'openings.json', opening_set)
    def portable_value(model, position):
        win, loss, _ = model.predict(observation(position, check_terminal=False))
        return win - loss
    audit_models = {name: (lambda position, cpu=model: portable_value(cpu, position))
                    for name, model in portable.items()}
    started = time.perf_counter()
    deadline = started + cfg['match_seconds']
    expected = inventory(cfg)
    games, nodes = [], 0
    for assignment in expected:
        if (output / 'STOP').exists() or time.perf_counter() + 20 >= deadline or nodes >= cfg['max_nodes']:
            break
        opening = opening_set['games'][assignment['opening_index']]['log']
        path = output / (assignment['id'] + '.json')
        record, used = play_game(opening, assignment, models, SEARCH, deadline - 15,
                                 cfg['max_nodes'] - nodes, lambda partial: _write(path, partial))
        nodes += used
        _write(path, record)
        audit = audit_game(record, opening, assignment, SEARCH, audit_models, deadline)
        item = {**assignment, **game_metrics(record), 'path': path.relative_to(root).as_posix(),
                'sha256': sha256_file(path), 'verification': audit}
        games.append(item)
        _write(output / 'progress.json', {'games': games, 'nodes': nodes})
        print(json.dumps({'game': assignment['id'], 'completed': record['complete'],
                          'moves': item['turns'], 'result': item['result']}), flush=True)
        if not record['complete']:
            break
    result = {**identity(root, protocol), 'schema': DIRECT_SCHEMA, 'expected_games': len(expected),
              'complete': len(games) == len(expected) and all(game['complete'] for game in games),
              'games': games, 'summary': summarize(games, pairs), 'nodes': nodes,
              'seconds': time.perf_counter() - started}
    _write(output / 'result.json', result)
    return result
