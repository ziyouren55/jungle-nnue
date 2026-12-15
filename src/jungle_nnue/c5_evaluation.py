"""C5 paired held-out screening and same-weight search comparisons."""
from collections import Counter, defaultdict
import time

from .c3_evaluation import native_binding, opening_interval
from .c3_expansion import evaluation_inventory, summarize_games
from .c3_rollouts import bound, evaluators, read, rules_families, search_target, search_turn
from .c3_training import read_jsonl
from .c3a_e0 import prior_rollout_families, score, write_csv
from .c4_evaluation import records_with_recovery, run_phase
from .engine.rules import Position
from .engine.verification import replay
from .restart_matches import _binding, _write, make_openings

REFERENCES = ('H0', 'B00', 'S-80')


def openings_protection(root, base):
    inputs = read(base / 'production/input.json')
    old = set(read(_binding(root, inputs['protected']))['families'])
    production = read(base / 'production/result.json')
    families = set()
    for entry in read_jsonl(_binding(root, production['game_index'])):
        source = read(_binding(root, entry['game']))
        families.update(rules_families(replay(source['log'])))
    return old | families, families


def tactical_guard(root, base, cfg, players):
    folder = base / 'tactics'
    folder.mkdir(exist_ok=True)
    output = folder / 'result.json'
    if output.exists():
        result = read(output)
        if result['players'] != players:
            raise ValueError('C5 tactical player bindings differ')
        return result
    c4 = read(_binding(root, cfg['c4_config']))
    original = read(root / c4['output'] / 'result.json')
    source = read(_binding(root, original['tactics']))
    fast, portable = evaluators(root, players)
    results = []
    for case in source['cases']:
        state = case['position']
        position = Position.from_dict(state)
        trials = {}
        for name in players:
            result = search_turn(position, fast[name], 960, 15, None)
            q, kind, error = search_target(state, result, portable[name])
            trials[name] = {'decision': result, 'q': q, 'kind': kind, 'portable_error': error,
                            'correct': result['move'] in case['oracle']['acceptable']}
        results.append({'case': case['root'], 'oracle': case['oracle'], 'models': trials})
    guards = {}
    for name in players:
        errors = [row for row in results if not row['models'][name]['correct']]
        guards[name] = {'correct': len(results) - len(errors),
                        'passed': not any(row['models']['H0']['correct'] or row['oracle']['type'] == 'immediate_win'
                                          for row in errors)}
    report = {'passed': True, 'players': players, 'results': results, 'guards': guards,
              'source': original['tactics']}
    _write(output, report)
    return report


def pair_differences(games, players, seed, repetitions):
    scores = defaultdict(dict)
    for item in games:
        task = item['assignment']
        key = task['opening'], task['swap']
        group = scores[task['pair'][0]]
        if key in group:
            raise ValueError('C5 duplicate paired opening or color')
        group[key] = score(item)
    output = {}
    for first in players:
        for second in players:
            if first == second:
                continue
            a, b = scores[first], scores[second]
            if a.keys() != b.keys():
                raise ValueError('C5 score cohorts differ')
            groups = defaultdict(list)
            for i, side in sorted(a):
                groups[i].append(a[i, side] - b[i, side])
            points = [point for items in groups.values() for point in items]
            output[f'{first}-{second}'] = {'difference': sum(points) / len(points),
                                           'opening_bootstrap_95': opening_interval(groups, seed, repetitions)}
    return output


def enough_time(run, seconds):
    return time.time() + seconds < run['deadline']


def develop(root, base, cfg, run):
    training = read(base / 'training/result.json')
    if not training['passed']:
        raise ValueError('C5 requires verified model exports before screening')
    parent = {**read(_binding(root, cfg['parent'])), 'cpus': cfg['cpus']}
    native_binding(root, parent)
    players = training['players']
    tactics = tactical_guard(root, base, cfg, players)
    protected, sample = openings_protection(root, base)
    menu = cfg['evaluation']
    openings = make_openings(menu, protected)['games']
    pairs = tuple((name, 'Misty-D4') for name in players)
    folder = base / 'evaluation'
    result_path = folder / 'result.json'
    if result_path.exists():
        results = read(result_path)
    else:
        if not enough_time(run, menu['seconds'] + menu['recovery_seconds']):
            raise TimeoutError('C5 remaining budget is shorter than its frozen development schedule')
        results = run_phase(root, folder, pairs, openings, players, parent, menu, sample)
    if not results['passed']:
        return results
    comparisons = pair_differences(results['games'], players, cfg['seed'], menu['bootstrap_samples'])
    candidates = [name for name in players if name not in REFERENCES
                  and comparisons[f'{name}-H0']['difference'] >= 0.05
                  and min(comparisons[f'{name}-{ref}']['difference'] for ref in REFERENCES[1:]) >= -0.05
                  and tactics['guards'][name]['passed']]
    candidates.sort(key=lambda name: (-comparisons[f'{name}-H0']['difference'], name))
    candidates = candidates[:2]
    results['comparisons'] = comparisons
    results['candidates'] = candidates
    _write(result_path, results)
    reported = {'passed': True, 'misty': bound(root, result_path), 'direct': None,
                'confirmation_candidates': [], 'champion': 'H0', 'candidates': candidates}
    if candidates:
        direct = {**menu, 'opening_seed': menu['opening_seed'] + 1000}
        if not enough_time(run, direct['seconds'] + direct['recovery_seconds']):
            reported['direct_status'] = 'pending_budget'
        else:
            external, _ = prior_rollout_families(root, [reported['misty']])
            direct_openings = make_openings(direct, protected | external)['games']
            direct_pairs = tuple((name, ref) for name in candidates for ref in ('H0', 'S-80'))
            result = run_phase(root, base / 'direct', direct_pairs, direct_openings, players, parent, direct, sample)
            reported['direct'] = bound(root, base / 'direct/result.json')
            reported['direct_status'] = 'complete' if result['passed'] else 'incomplete'
            if result['passed']:
                scores = result['pairings']
                reported['confirmation_candidates'] = [
                    name for name in candidates if scores[f'{name}/H0']['score_fraction'] >= 0.55
                    and scores[f'{name}/S-80']['score_fraction'] >= 0.50]
    _write(base / 'development.json', reported)
    return reported


def search_validation(root, base, cfg, run):
    """Compare two higher node budgets against 768 with all weights held fixed."""
    folder = base / 'search'
    folder.mkdir(exist_ok=True)
    result_path = folder / 'result.json'
    if result_path.exists():
        return read(result_path)
    parent = {**read(_binding(root, cfg['parent'])), 'cpus': cfg['cpus'], 'search_seconds_guard': 15}
    settings = {**cfg['search_validation'], 'nodes': 768, 'recovery_seconds': 600,
                'bootstrap_samples': cfg['evaluation']['bootstrap_samples']}
    if not enough_time(run, settings['seconds'] + settings['recovery_seconds']):
        return {'passed': False, 'status': 'pending_budget'}
    protected, sampled = openings_protection(root, base)
    development = read(base / 'development.json')
    played = [development['misty']]
    if development['direct']:
        played.append(development['direct'])
    tested, _ = prior_rollout_families(root, played)
    openings = make_openings(settings, protected | tested)['games']
    labels = {f'N{n}': n for n in settings['budgets']}
    players = {name: parent['model'] for name in labels}
    pairs = tuple((name, 'N768') for name in players if name != 'N768')
    tasks = evaluation_inventory(settings, cfg['seed'], pairs)
    for task in tasks:
        task['player_nodes'] = {name: labels[name] for name in task['players']}
    result = records_with_recovery(root, folder, tasks, openings, players, parent, settings)
    passed, summaries = summarize_games(result['games'], settings, cfg['seed'], len(tasks), pairs)
    overlap = 0
    audit = Counter()
    for item in result['games']:
        log = read(_binding(root, item))['log']
        overlap += bool(rules_families(replay(log)) & sampled)
        audit.update({key: value for key, value in item['audit'].items() if key != 'max_error'})
    report = {**result, 'passed': passed and not overlap, 'pairings': summaries, 'checked': dict(audit),
              'overlap_games': overlap, 'higher_q_relabel_executed': False}
    write_csv(folder / 'games.csv', result['games'], openings)
    _write(result_path, report)
    return report
