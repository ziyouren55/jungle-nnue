"""Independent C3 pilot comparison and opening-family uncertainty estimates."""
from collections import Counter, defaultdict
import random

from .c3_rollouts import (bound, opening_exclusions, protected_families, read, rules_families,
                          run_schedule)
from .data.development import sha256_file
from .data.supervision_study import committed_config
from .engine.verification import replay
from .restart_matches import _binding, _path, _write, make_openings

DIRECT = (('S', 'R0'), ('C1', 'R0'), ('C3', 'R0'), ('C3', 'C1'))
NATIVE = tuple((name, 'Misty-D4') for name in ('R0', 'S', 'C1', 'C3'))


def inventory(settings):
    tasks = []
    for prefix, selected, count in (('direct', DIRECT, settings['opening_count']),
                                    ('misty', NATIVE, settings['native_opening_count'])):
        for opening in range(count):
            for first, second in selected:
                for swap in (0, 1):
                    players = [first, second]
                    if swap:
                        players.reverse()
                    tasks.append({'id': f'{prefix}-{first}-{second}-o{opening:02d}-s{swap}',
                                  'opening': opening, 'players': players, 'pair': [first, second],
                                  'swap': swap, 'nodes': settings['nodes']})
    return tasks


def opening_interval(by_opening, seed, samples):
    """Resample whole opening families with their two color assignments."""
    means = [sum(scores) / len(scores) for _, scores in sorted(by_opening.items())]
    if len(means) < 2:
        return None
    rng = random.Random(seed)
    estimates = sorted(sum(rng.choices(means, k=len(means))) / len(means) for _ in range(samples))
    return [estimates[int(samples * 0.025)], estimates[int(samples * 0.975) - 1]]


def tally(items, cfg):
    grouped = defaultdict(lambda: defaultdict(list))
    reasons = defaultdict(Counter)
    for item in items:
        task = item['assignment']
        first, second = task['pair']
        label = f'{first}/{second}'
        winner = item['result']['winner']
        score = 0.5 if winner == 0 else float(task['players'][0 if winner == 1 else 1] == first)
        grouped[label][task['opening']].append(score)
        reasons[label][item['result']['reason']] += 1
    result = {}
    settings = cfg['evaluation']
    for first, second in DIRECT + NATIVE:
        name = f'{first}/{second}'
        groups = grouped[name]
        scores = [score for value in groups.values() for score in value]
        expected_count = settings['native_opening_count'] if second == 'Misty-D4' else settings['opening_count']
        complete = len(groups) == expected_count and all(len(pair) == 2 for pair in groups.values())
        result[name] = {'complete': complete, 'games': len(scores), 'wins': scores.count(1.0),
                        'draws': scores.count(0.5), 'losses': scores.count(0.0),
                        'score_fraction': sum(scores) / len(scores) if scores else None,
                        'opening_bootstrap_95': (opening_interval(groups, cfg['seed'],
                                                                  settings['bootstrap_samples'])
                                                 if complete else None),
                        'opening_count': len(groups), 'terminal_reasons': dict(reasons[name])}
    return result


def native_binding(root, cfg):
    _binding(root, cfg['native_binary'])
    reference = read(_binding(root, cfg['native_provenance']))
    if not reference['success']:
        raise ValueError('Misty build receipt failed')
    for path, sha in reference['source_sha256'].items():
        _binding(root, {'path': f'reference-sources/misty-jungle/{path}', 'sha256': sha})


def evaluate(root, cfg, recovery_path=None):
    base = _path(root, cfg['output'])
    trained = read(base / 'training/result.json')
    if not trained['passed'] or trained['initial_model'] != cfg['model']:
        raise ValueError('training does not bind the frozen R0 model')
    players = {'R0': cfg['model']}
    for name in ('S', 'C1', 'C3'):
        arm = trained['arms'][name]
        _binding(root, arm['result'])
        players[name] = arm['model']
    native_binding(root, cfg)
    protected, _ = protected_families(root, cfg)
    sampled = set()
    for phase in ('smoke', 'production'):
        for item in read(base / phase / 'result.json')['games']:
            sampled.update(rules_families(replay(read(_binding(root, item))['log'])))
    settings = cfg['evaluation']
    openings = make_openings(settings, opening_exclusions(root, cfg, protected | sampled))
    folder = base / 'evaluation'
    tasks = inventory(settings)
    recovery_info = None
    if recovery_path is None:
        results = run_schedule(root, folder, tasks, openings['games'], players, cfg, settings['seconds'])
    else:
        ref = committed_config(root, recovery_path)
        source_config = _binding(root, ref['original_config'])
        if ref['schema'] != 'jungle-c3-evaluation-recovery-v1' or read(source_config) != cfg:
            raise ValueError('recovery configuration does not match the original experiment')
        parent_path = folder / 'result.json'
        parent = read(parent_path)
        schedule_path = folder / 'schedule.json'
        schedule = read(schedule_path)['schedule']
        if (parent['passed'] or parent['schedule_sha256'] != sha256_file(schedule_path)
                or schedule['tasks'] != tasks or schedule['openings'] != openings['games']
                or schedule['players'] != players or parent['expected'] != len(tasks)):
            raise ValueError('recovery requires a matching incomplete original schedule')
        completed = {item['assignment']['id']: item for item in parent['games']}
        for item in completed.values():
            _binding(root, item)
        pending = [task for task in tasks if task['id'] not in completed]
        folder = folder / 'recovery'
        remaining = run_schedule(root, folder, pending, openings['games'], players, cfg, ref['seconds'])
        recovery_info = {'original': bound(root, parent_path), 'original_complete': len(completed),
                         'recovered_complete': len(remaining['games']),
                         'seconds': remaining['wall_seconds'], 'config': bound(root, recovery_path)}
        results = {**remaining, 'games': parent['games'] + remaining['games'], 'expected': len(tasks),
                   'wall_seconds': parent['wall_seconds'] + remaining['wall_seconds']}
    aggregates = tally(results['games'], cfg)
    eligible = len(results['games']) == results['expected'] and all(item['complete'] for item in aggregates.values())
    admit = False
    if eligible:
        threshold = settings['minimum_promotion_points']
        c3_vs_r0, c3_vs_c1 = (aggregates[key] for key in ('C3/R0', 'C3/C1'))
        c3_vs_misty, r0_vs_misty = (aggregates[key]['score_fraction'] for key in ('C3/Misty-D4', 'R0/Misty-D4'))
        admit = (c3_vs_r0['score_fraction'] >= 0.5 + threshold
                 and c3_vs_r0['opening_bootstrap_95'][0] > 0.5
                 and c3_vs_c1['opening_bootstrap_95'][0] > 0.5
                 and c3_vs_misty - r0_vs_misty >= -threshold)
    later_overlap = 0
    for item in results['games']:
        states = replay(read(_binding(root, item))['log'])
        later_overlap += bool(rules_families(states) & sampled)
    counters = Counter()
    for item in results['games']:
        counters.update({key: value for key, value in item['audit'].items() if key != 'max_error'})
    report = {**results, 'passed': eligible, 'c3_replication_gate': admit,
              'champion': 'R0', 'opening_seeds': [game['seed'] for game in openings['games']],
              'pairings': aggregates, 'checked': dict(counters),
              'max_portable_pv_error': max((item['audit']['max_error'] for item in results['games']), default=0.0),
              'games_with_later_training_rollout_board_overlap': later_overlap,
              'training': bound(root, base / 'training/result.json')}
    if recovery_info is not None:
        report['recovery'] = recovery_info
    _write(folder / 'result.json', report)
    return report
