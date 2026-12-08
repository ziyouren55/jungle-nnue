"""Frozen expanded C3 collection and matched evaluation."""
from collections import Counter, defaultdict
import random

from .c3_evaluation import native_binding, opening_interval
from .c3_rollouts import (bound, derive, evaluators, model_identity, opening_exclusions,
                          protected_families, read, rules_families, run_schedule)
from .engine.verification import replay
from .restart_matches import _binding, _path, _write, make_openings

H512_PAIRS = (('C1', 'H0'), ('C3', 'H0'), ('C3A', 'H0'), ('C3Late', 'H0'),
              ('C3', 'C1'), ('C3A', 'C3'))
H128_PAIRS = (('R128Early', 'R128'), ('R128Late', 'R128'))
NATIVE = tuple((label, 'Misty-D4') for label in
               ('H0', 'S', 'C1', 'C3', 'C3A', 'C3Late', 'R128', 'R128Early', 'R128Late'))
PAIRS = H512_PAIRS + H128_PAIRS + NATIVE


def prior_protection(root, cfg):
    protected, older_games = protected_families(root, cfg)
    for ref in cfg['protected_rl_results']:
        prior = read(_binding(root, ref))
        if len(prior['games']) != prior['expected']:
            raise ValueError('protected H128 result lacks complete schedule coverage')
        for item in prior['games']:
            record = read(_binding(root, item))
            protected.update(rules_families(replay(record['log'])))
            older_games += 1
    return protected, older_games


def rollout_inventory(settings, seed):
    tags = []
    for name, count in settings['opponent_games'].items():
        if count <= 0 or count % 2:
            raise ValueError('rollout opponents require positive, color-matched quotas')
        for index in range(count):
            tags.append((name, index % 2))
    if len(tags) != settings['opening_count']:
        raise ValueError('rollout quota and opening count differ')
    random.Random(seed).shuffle(tags)
    return [{'id': f'g{index:03d}', 'opening': index, 'nodes': settings['nodes'],
             'players': ['H0', name] if swap == 0 else [name, 'H0'],
             'opponent': name, 'swap': swap} for index, (name, swap) in enumerate(tags)]


def collect(root, cfg):
    model_identity(root, {**cfg, 'model_key': 'terra-h512'})
    base = _path(root, cfg['output']) / 'production'
    if (base / 'dataset.json').exists():
        raise ValueError('expanded rollout dataset already exists')
    settings = cfg['production']
    protected, older_games = prior_protection(root, cfg)
    opening_set = make_openings(settings, opening_exclusions(root, cfg, protected))
    tasks = rollout_inventory(settings, cfg['seed'])
    bindings = {'H0': cfg['model'], **cfg['opponents']}
    result = run_schedule(root, base, tasks, opening_set['games'], bindings, cfg, settings['seconds'])
    bytes_used = sum(path.stat().st_size for path in base.glob('*.json'))
    if bytes_used > settings['max_artifact_bytes']:
        raise ValueError('expanded rollout disk budget exceeded')
    _, portable = evaluators(root, {'H0': cfg['model']})
    dataset = derive(root, base, result['games'], opening_set['games'], portable['H0'], protected,
                     settings, cfg['seed'], learner='H0')
    colliding = set(dataset['collisions'])
    by_opponent = {}
    for name in settings['opponent_games']:
        group = [item for item in result['games'] if item['assignment']['opponent'] == name]
        counts = Counter()
        for item in group:
            task, winner = item['assignment'], item['result']['winner']
            if winner == 0:
                label = 'draw'
            elif name == 'H0':
                label = 'self_decisive'
            else:
                label = 'win' if task['players'][0 if winner == 1 else 1] == 'H0' else 'loss'
            counts[label] += 1
            counts['decisive'] += winner != 0
            counts['kept_games'] += task['id'] not in colliding
            counts['all_played_plies'] += item['audit']['moves']
        by_opponent[name] = {'planned': settings['opponent_games'][name], 'complete': len(group), **counts}
    _write(base / 'result.json', {**result, 'by_opponent': by_opponent, 'bytes': bytes_used,
                                  'protected_games': older_games, 'protected_families': len(protected)})
    path = base / 'dataset.json'
    report = {**dataset, 'learner': 'H0', 'by_opponent': by_opponent, 'rollouts': bound(root, base / 'result.json')}
    _write(path, report)
    return report


def evaluation_inventory(settings, seed, pairs=PAIRS):
    tasks = []
    for first, second in pairs:
        native = second == 'Misty-D4'
        prefix = 'misty' if native else 'direct'
        count = settings['native_opening_count'] if native else settings['opening_count']
        for opening in range(count):
            for swap in (0, 1):
                players = [first, second] if swap == 0 else [second, first]
                tasks.append({'id': f'{prefix}-{first}-{second}-o{opening:02d}-s{swap}',
                              'opening': opening, 'players': players, 'pair': [first, second],
                              'swap': swap, 'nodes': settings['nodes']})
    random.Random(seed).shuffle(tasks)
    return tasks


def summarize_games(items, settings, seed, expected, pairs=PAIRS):
    games = defaultdict(lambda: defaultdict(list))
    endings = defaultdict(Counter)
    for item in items:
        task, outcome = item['assignment'], item['result']
        first, second = task['pair']
        pair = f'{first}/{second}'
        winner = outcome['winner']
        point = 0.5 if not winner else float(first == task['players'][0 if winner == 1 else 1])
        games[pair][task['opening']].append(point)
        endings[pair][outcome['reason']] += 1
    summary = {}
    for first, second in pairs:
        name = f'{first}/{second}'
        grouped = games[name]
        points = [score for group in grouped.values() for score in group]
        need = settings['native_opening_count'] if second == 'Misty-D4' else settings['opening_count']
        complete = len(grouped) == need and all(len(group) == 2 for group in grouped.values())
        summary[name] = {'complete': complete, 'games': len(points), 'wins': points.count(1.0),
                         'draws': points.count(0.5), 'losses': points.count(0.0),
                         'score_fraction': sum(points) / len(points) if points else None,
                         'opening_bootstrap_95': (opening_interval(grouped, seed, settings['bootstrap_samples'])
                                                  if complete else None),
                         'opening_scores': {str(index): sorted(scores) for index, scores in sorted(grouped.items())},
                         'terminal_reasons': dict(endings[name])}
    complete = len(items) == expected and all(row['complete'] for row in summary.values())
    return complete, summary


def evaluate(root, cfg, recover=False):
    base = _path(root, cfg['output'])
    training_path = base / 'training/result.json'
    trained = read(training_path)
    if not trained['passed'] or trained['baseline'] != cfg['model']:
        raise ValueError('expanded training does not bind the H512 baseline')
    historical = cfg['historical_h128']
    players = {'H0': cfg['model'], 'R128': historical['baseline'], 'R128Late': historical['late'],
               'R128Early': trained['historical_early']}
    players.update({name: item['model'] for name, item in trained['arms'].items()})
    expected_players = {name for pair in PAIRS for name in pair} - {'Misty-D4'}
    if set(players) != expected_players:
        raise ValueError('expanded evaluation player inventory differs')
    native_binding(root, cfg)
    protected, _ = prior_protection(root, cfg)
    sample = set()
    for item in read(base / 'production/result.json')['games']:
        sample.update(rules_families(replay(read(_binding(root, item))['log'])))
    settings = cfg['evaluation']
    openings = make_openings(settings, opening_exclusions(root, cfg, protected | sample))
    tasks = evaluation_inventory(settings, cfg['seed'])
    folder = base / 'evaluation'
    recovery = None
    if recover:
        previous_path = folder / 'result.json'
        previous = read(previous_path)
        schedule = read(folder / 'schedule.json')['schedule']
        if previous['passed'] or schedule['tasks'] != tasks or schedule['players'] != players or schedule['openings'] != openings['games']:
            raise ValueError('recovery requires an incomplete frozen expanded evaluation')
        complete_ids = {item['assignment']['id'] for item in previous['games']}
        folder = folder / 'recovery'
        pending = [task for task in tasks if task['id'] not in complete_ids]
        result = run_schedule(root, folder, pending, openings['games'], players, cfg, settings['recovery_seconds'])
        recovery = {'source': bound(root, previous_path), 'first_games': len(previous['games']),
                    'added_games': len(result['games'])}
        result = {**result, 'games': previous['games'] + result['games'], 'expected': len(tasks),
                  'wall_seconds': previous['wall_seconds'] + result['wall_seconds']}
    else:
        result = run_schedule(root, folder, tasks, openings['games'], players, cfg, settings['seconds'])
    passed, scores = summarize_games(result['games'], settings, cfg['seed'], len(tasks))
    overlap = 0
    audits = Counter()
    for item in result['games']:
        record = read(_binding(root, item))
        overlap += bool(rules_families(replay(record['log'])) & sample)
        audits.update({key: value for key, value in item['audit'].items() if key != 'max_error'})
    output = {**result, 'passed': passed, 'pairings': scores, 'checked': dict(audits),
              'opening_seeds': [item['seed'] for item in openings['games']], 'recovery': recovery,
              'evaluation_games_with_training_board_overlap': overlap,
              'training': bound(root, training_path)}
    _write(folder / 'result.json', output)
    return output
