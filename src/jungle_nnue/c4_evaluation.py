"""Independent development openings, tactical checks, and paired C4 screening."""
from collections import Counter, defaultdict
import random
import time

from .c3_evaluation import native_binding, opening_interval
from .c3_expansion import evaluation_inventory, prior_protection, summarize_games
from .c3_rollouts import bound, evaluators, opening_exclusions, read, rules_families, run_schedule, search_target, search_turn
from .c3_training import read_jsonl, rl_rows
from .c3a_e0 import prior_rollout_families, score, write_csv
from .c4_audit import read_parent, tactical_oracle
from .c4_training import ARMS
from .engine.rules import Position
from .engine.verification import independent_outcome, replay
from .restart_matches import _binding, _write, make_openings

REFERENCES = ('H0', 'S-80', 'B00')


def player_bindings(root, base, cfg):
    parent = read_parent(root, cfg)
    trained = read(base / 'training/result.json')
    if (not trained['passed'] or trained['h0'] != parent['model']
            or set(trained['arms']) != set(ARMS) or not trained['reproduced_historical_c3a']):
        raise ValueError('C4 evaluation requires all six verified training arms')
    players = {'H0': parent['model'], **{name: row['model'] for name, row in trained['arms'].items()}}
    native_binding(root, parent)
    return parent, players


def near_den(state):
    return any(state['board'][square] > 0 for square in (2, 4, 10)) or any(
        state['board'][square] < 0 for square in (52, 58, 60))


def tactical_study(root, base, cfg, parent, players):
    folder = base / 'tactics'
    folder.mkdir(exist_ok=True)
    path = folder / 'result.json'
    if path.exists():
        report = read(path)
        if report['bindings'] != players:
            raise ValueError('tactical models differ')
        return report
    audited = read(base / 'audit/audit.json')
    index = list(read_jsonl(_binding(root, audited['dev_index'])))
    rows = rl_rows(root, read(_binding(root, cfg['dataset']))['splits']['dev'])
    order = list(range(len(rows)))
    random.Random(parent['seed']).shuffle(order)
    counts = Counter()
    by_game = Counter()
    seen, cases = set(), []
    for i in order:
        state, info = rows[i]['position'], index[i]
        if info['family'] in seen or by_game[info['game']] >= 2 or not near_den(state):
            continue
        oracle = tactical_oracle(state)
        if oracle and counts[oracle['type']] < 16:
            counts[oracle['type']] += 1
            by_game[info['game']] += 1
            seen.add(info['family'])
            cases.append({'root': info['id'], 'game': info['game'], 'position': state, 'oracle': oracle})
    if not cases:
        raise ValueError('no independently verified held-out tactical cases')
    _write(folder / 'cases.json', {'source': audited['dev_index'], 'cases': cases})
    fast, portable = evaluators(root, players)
    deadline = time.monotonic() + 300
    for case in cases:
        state = case['position']
        position = Position.from_dict(state)
        if independent_outcome(state) is not None:
            raise ValueError('tactical root is terminal')
        case['results'] = {}
        for name, model in fast.items():
            budgets = (768, 960, 3072, 6144) if name == 'H0' else (960,)
            trials = {}
            for budget in budgets:
                decision = search_turn(position, model, budget, 15, lambda: time.monotonic() >= deadline)
                if decision['stop_reason'] in ('time_budget', 'cancelled'):
                    raise TimeoutError('C4 held-out tactic exceeded search guard')
                q, kind, error = search_target(state, decision, portable[name])
                trials[str(budget)] = {**decision, 'q': q, 'q_source': kind, 'portable_error': error,
                                       'correct': decision['move'] in case['oracle']['acceptable']}
            case['results'][name] = trials
    summary = {}
    for name in players:
        score_key = '960'
        correct = sum(row['results'][name][score_key]['correct'] for row in cases)
        missed_wins = sum(not row['results'][name][score_key]['correct']
                          for row in cases if row['oracle']['type'] == 'immediate_win')
        regressions = sum(row['results']['H0'][score_key]['correct'] and not row['results'][name][score_key]['correct']
                          for row in cases)
        summary[name] = {'correct': correct, 'regressions_from_h0': regressions,
                         'missed_immediate_wins': missed_wins, 'guard_passed': not (regressions or missed_wins)}
    h0 = {str(n): sum(row['results']['H0'][str(n)]['correct'] for row in cases)
          for n in (768, 960, 3072, 6144)}
    report = {'bindings': players, 'case_counts': dict(counts), 'source_games': len(by_game),
              'h0_budget_correct': h0, 'models': summary, 'cases': cases}
    _write(path, report)
    return report


def test_openings(root, parent, cfg):
    e0 = read(_binding(root, cfg['e0_config']))
    original, _ = prior_protection(root, parent)
    newer, _ = prior_rollout_families(root, e0['protected_expansion_results'] + [cfg['e0_result']])
    training, _ = prior_rollout_families(root, e0['protected_rollouts'])
    return opening_exclusions(root, parent, original | newer), training


def records_with_recovery(root, folder, tasks, openings, players, parent, settings):
    result = run_schedule(root, folder, tasks, openings, players, parent, settings['seconds'])
    if len(result['games']) != len(tasks):
        first_path = folder / 'first-result.json'
        if not first_path.exists():
            _write(first_path, result)
        completed = {item['assignment']['id'] for item in result['games']}
        missing = [task for task in tasks if task['id'] not in completed]
        extra = run_schedule(root, folder / 'recovery', missing, openings, players, parent, settings['recovery_seconds'])
        result['games'] += extra['games']
        result['recovered_games'] = len(extra['games'])
        result['recovery'] = bound(root, folder / 'recovery/schedule.json')
        result['wall_seconds'] += extra['wall_seconds']
    expected = {task['id']: task for task in tasks}
    ids = set()
    for item in result['games']:
        task = item['assignment']
        identifier = task['id']
        if identifier in ids or task != expected[identifier]:
            raise ValueError('C4 schedule assignment is duplicate or changed')
        ids.add(identifier)
    return result


def pairs_with_diffs(items, seed, samples):
    indexed = defaultdict(dict)
    for item in items:
        task = item['assignment']
        indexed[task['pair'][0]][task['opening'], task['swap']] = score(item)
    contrasts = [('B10', 'B00'), ('B20', 'B10'), ('B01', 'B00'), ('B21', 'B20')]
    contrasts += [(name, ref) for name in ARMS if name != 'S-80' for ref in REFERENCES if name != ref]
    output = {}
    for name, ref in contrasts:
        if not indexed[name] or indexed[name].keys() != indexed[ref].keys():
            continue
        groups = defaultdict(list)
        for opening, swap in sorted(indexed[name]):
            groups[opening].append(indexed[name][opening, swap] - indexed[ref][opening, swap])
        flat = [delta for group in groups.values() for delta in group]
        output[f'{name}-{ref}'] = {'difference': sum(flat) / len(flat),
                                   'interval': opening_interval(groups, seed, samples),
                                   'improved': sum(delta > 0 for delta in flat),
                                   'equal': flat.count(0), 'regressed': sum(delta < 0 for delta in flat)}
    return output


def run_phase(root, folder, pairs, openings, players, parent, settings, training):
    tasks = evaluation_inventory(settings, parent['seed'], pairs)
    result = records_with_recovery(root, folder, tasks, openings, players, parent, settings)
    passed, summaries = summarize_games(result['games'], settings, parent['seed'], len(tasks), pairs)
    overlaps = 0
    audit = Counter()
    for item in result['games']:
        game = read(_binding(root, item))
        overlaps += bool(rules_families(replay(game['log'])) & training)
        audit.update({key: value for key, value in item['audit'].items() if key != 'max_error'})
    report = {**result, 'passed': passed and overlaps == 0, 'pairings': summaries, 'audit': dict(audit),
              'training_overlap_games': overlaps}
    write_csv(folder / 'games.csv', result['games'], openings)
    _write(folder / 'result.json', report)
    return report


def evaluation(root, cfg, base):
    parent, players = player_bindings(root, base, cfg)
    tactics = tactical_study(root, base, cfg, parent, players)
    protected, training = test_openings(root, parent, cfg)
    parent = {**parent, 'cpus': cfg['cpus']}
    output = base / 'evaluation'
    settings = cfg['eval']
    opening_set = make_openings(settings, protected)
    external = run_phase(root, output, tuple((name, 'Misty-D4') for name in players),
                         opening_set['games'], players, parent, settings, training)
    if not external['passed']:
        return external
    comparisons = pairs_with_diffs(external['games'], parent['seed'], settings['bootstrap_samples'])
    direct_cfg = cfg['direct']
    candidates = [name for name in ARMS if name not in REFERENCES
                  and tactics['models'][name]['guard_passed']
                  and comparisons[f'{name}-B00']['difference'] > 0
                  and comparisons[f'{name}-H0']['difference'] >= direct_cfg['external_min_h0']]
    candidates.sort(key=lambda name: (-comparisons[f'{name}-H0']['difference'],
                                      -comparisons[f'{name}-S-80']['difference'], name))
    candidates = candidates[:direct_cfg['max_candidates']]
    external['comparisons'] = comparisons
    external['candidates'] = candidates
    _write(output / 'result.json', external)
    direct_path = None
    passes = []
    direct_checks_passed = True
    if candidates:
        external_families = set()
        for item in external['games']:
            external_families.update(rules_families(replay(read(_binding(root, item))['log'])))
        opens = make_openings(direct_cfg, protected | external_families)['games']
        pairs = tuple((model, reference) for model in candidates for reference in REFERENCES[:2])
        direct = run_phase(root, base / 'direct', pairs, opens, players, parent, direct_cfg, training)
        direct_path = bound(root, base / 'direct/result.json')
        direct_checks_passed = direct['passed']
        if direct_checks_passed:
            passes = [name for name in candidates if
                      direct['pairings'][f'{name}/H0']['score_fraction'] >= direct_cfg['direct_min_h0']]
    report = {'passed': direct_checks_passed, 'external': bound(root, output / 'result.json'),
              'tactics': bound(root, base / 'tactics/result.json'), 'direct': direct_path,
              'direct_candidates': candidates, 'confirmation_candidates': passes, 'champion': 'H0'}
    _write(base / 'result.json', report)
    return report
