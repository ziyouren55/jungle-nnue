"""Run the preregistered C3A screening match without new model updates."""
from collections import Counter, defaultdict
import csv

from .c3_evaluation import native_binding, opening_interval
from .c3_expansion import evaluation_inventory, prior_protection, summarize_games
from .c3_rollouts import RULES, bound, opening_exclusions, read, rules_families, run_schedule
from .data.development import sha256_file
from .engine.verification import replay
from .restart_matches import _binding, _path, _write, make_openings

ARMS = ('H0', 'S', 'C3', 'C3A')
DIRECT = tuple(('C3A', opponent) for opponent in ARMS[:3])
EXTERNAL = tuple((name, 'Misty-D4') for name in ARMS)
PAIRS = DIRECT + EXTERNAL


def score(item):
    task = item['assignment']
    winner = item['result']['winner']
    return 0.5 if winner == 0 else float(task['players'][0 if winner == 1 else 1] == task['pair'][0])


def paired_external(items, settings, seed):
    scores = defaultdict(dict)
    for item in items:
        task = item['assignment']
        name, opponent = task['pair']
        if opponent != 'Misty-D4':
            continue
        key = task['opening'], task['swap']
        if key in scores[name]:
            raise ValueError('duplicate external assignment')
        scores[name][key] = score(item)
    paired = {}
    for name in ARMS[:3]:
        aligned = scores['C3A'].keys() & scores[name].keys()
        if len(aligned) != 2 * settings['native_opening_count']:
            continue
        groups = defaultdict(list)
        for index, swap in sorted(aligned):
            groups[index].append(scores['C3A'][index, swap] - scores[name][index, swap])
        deltas = [point for values in groups.values() for point in values]
        paired[name] = {'games': len(deltas), 'improved': sum(point > 0 for point in deltas),
                        'equal': deltas.count(0.0), 'regressed': sum(point < 0 for point in deltas),
                        'score_difference': sum(deltas) / len(deltas),
                        'opening_bootstrap_95': opening_interval(groups, seed, settings['bootstrap_samples'])}
    return paired


def prior_rollout_families(root, refs):
    positions = set()
    games = 0
    for ref in refs:
        result = read(_binding(root, ref))
        if len(result['games']) != result['expected']:
            raise ValueError('bound reference schedule is incomplete')
        for item in result['games']:
            record = read(_binding(root, item))
            if record['status'] != 'terminal' or record['log']['result'] != item['result']:
                raise ValueError('bound reference game or rule outcome differs')
            positions.update(rules_families(replay(record['log'])))
            games += 1
    return positions, games


def frozen_inputs(root, cfg):
    settings = cfg['evaluation']
    if (cfg['schema'] != 'jungle-c3a-e0-v1' or cfg['rules'] != RULES
            or settings['opening_count'] != 24 or settings['native_opening_count'] != 24
            or settings['opening_plies'] != 16 or settings['nodes'] != 960):
        raise ValueError('E0 rule, opening, or search settings differ')
    training = read(_binding(root, cfg['training']))
    expected = {'H0': training['baseline'], **{name: training['arms'][name]['model'] for name in ARMS[1:]}}
    if not training['passed'] or cfg['players'] != expected:
        raise ValueError('E0 training receipt and frozen model bindings differ')
    for name, ref in expected.items():
        _binding(root, ref)
        if name != 'H0':
            arm = read(_binding(root, training['arms'][name]['result']))
            if arm['steps'] != 512 or arm['binding']['frozen_start'] != expected['H0'] or arm['model'] != ref:
                raise ValueError('E0 candidates must be frozen common 512-step exports')
    native_binding(root, cfg)
    previous = read(_binding(root, cfg['parent_protocol']))
    protected, old_count = prior_protection(root, previous)
    expanded, expanded_count = prior_rollout_families(root, cfg['protected_expansion_results'])
    training_boards, training_count = prior_rollout_families(root, cfg['protected_rollouts'])
    excluded = opening_exclusions(root, previous, protected | expanded)
    openings = make_openings(settings, excluded)
    evidence = {'protected_games': old_count + expanded_count, 'opening_exclusion_families': len(excluded),
                'training_overlap_rollouts': training_count,
                'opening_seeds': [entry['seed'] for entry in openings['games']],
                'model_bindings': expected, 'Misty-D4': cfg['native_binary'], 'training': cfg['training']}
    return openings['games'], training_boards, evidence


def write_csv(path, items, openings):
    temporary = path.with_suffix('.part')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('matchup', 'opening_seed', 'left_model_color', 'score', 'winner', 'ending',
                         'played_plies', 'game_path', 'sha256'))
        schedule_order = sorted(items, key=lambda item: (item['assignment']['pair'], item['assignment']['opening'],
                                                        item['assignment']['swap']))
        for item in schedule_order:
            task, outcome = item['assignment'], item['result']
            writer.writerow(('/'.join(task['pair']), openings[task['opening']]['seed'],
                             'white' if task['swap'] else 'black', score(item), outcome['winner'],
                             outcome['reason'], item['audit']['moves'], item['path'], item['sha256']))
    temporary.replace(path)


def finish(root, folder, result, tasks, openings, training_boards, evidence, cfg):
    expected = {task['id']: task for task in tasks}
    records = result['games']
    completed = {}
    counts = Counter()
    later_overlap = 0
    for item in records:
        task = item['assignment']
        game_id = task['id']
        if game_id in completed or task != expected[game_id]:
            raise ValueError('duplicate or misassigned verified E0 game')
        record = read(_binding(root, item))
        if record['status'] != 'terminal' or record['assignment'] != task or record['log']['result'] != item['result']:
            raise ValueError('verified E0 terminal metadata changed')
        later_overlap += bool(rules_families(replay(record['log'])) & training_boards)
        completed[game_id] = item
        counts.update({key: value for key, value in item['audit'].items() if key != 'max_error'})
    settings = cfg['evaluation']
    passed, scores = summarize_games(records, settings, cfg['seed'], len(tasks), PAIRS)
    external = paired_external(records, settings, cfg['seed'])
    advance = False
    if passed:
        direct = scores['C3A/H0']
        misty = external['H0']
        advance = (direct['score_fraction'] >= settings['min_direct']
                   and direct['opening_bootstrap_95'][0] > 0.5
                   and misty['score_difference'] >= settings['min_external_difference']
                   and misty['opening_bootstrap_95'][0] > 0)
    report = {**result, **evidence, 'passed': passed, 'stage_screen_passed': advance, 'champion': 'H0',
              'pairings': scores, 'paired_external_against_c3a': external, 'checked': dict(counts),
              'games_with_training_overlap_after_public_prefix': later_overlap,
              'max_portable_pv_error': max((item['audit']['max_error'] for item in records), default=0.0)}
    write_csv(folder / 'games.csv', records, openings)
    _write(folder / 'result.json', report)
    return report


def evaluate(root, cfg, recover=False):
    openings, training_boards, evidence = frozen_inputs(root, cfg)
    settings = cfg['evaluation']
    tasks = evaluation_inventory(settings, cfg['seed'], PAIRS)
    folder = _path(root, cfg['output']) / 'evaluation'
    if not recover:
        result = run_schedule(root, folder, tasks, openings, cfg['players'], cfg, settings['seconds'])
    else:
        source = folder / 'result.json'
        previous = read(source)
        schedule_path = folder / 'schedule.json'
        schedule = read(schedule_path)['schedule']
        if (previous['passed'] or previous['schedule_sha256'] != sha256_file(schedule_path)
                or schedule['tasks'] != tasks or schedule['players'] != cfg['players']
                or schedule['openings'] != openings):
            raise ValueError('E0 recovery requires the original incomplete frozen schedule')
        ids = {item['assignment']['id'] for item in previous['games']}
        remaining = [task for task in tasks if task['id'] not in ids]
        folder /= 'recovery'
        extra = run_schedule(root, folder, remaining, openings, cfg['players'], cfg, settings['recovery_seconds'])
        result = {**extra, 'games': previous['games'] + extra['games'], 'expected': len(tasks),
                  'wall_seconds': previous['wall_seconds'] + extra['wall_seconds'],
                  'recovery': {'first_result': bound(root, source), 'first_games': len(ids),
                               'recovered_games': len(extra['games'])}}
    return finish(root, folder, result, tasks, openings, training_boards, evidence, cfg)
