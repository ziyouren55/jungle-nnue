"""C7 labels from independently audited full-window searches at each child."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
import random
import time

from .c3_rollouts import bound, evaluators, read, search_target, search_turn, write_rows
from .c3_training import read_jsonl
from .engine.context import observation
from .engine.rules import Position
from .engine.verification import independent_moves, independent_outcome, independent_play
from .restart_matches import _binding, _family, _write


def selection(rows, seed):
    train = defaultdict(list)
    for row in rows:
        if row['split'] == 'train':
            train[row['game_id']].append(row)
    rng = random.Random(seed + 70)
    pools = []
    for game_id in sorted(train):
        roots = sorted(train[game_id], key=lambda row: row['state']['ply'])
        if len(roots) != 4:
            raise ValueError('C7 expects the four verified C6 roots per game')
        pair = [rng.choice(roots[:2]), rng.choice(roots[2:])]
        rng.shuffle(pair)
        pools.append(pair)
    rng.shuffle(pools)
    primary = [pair[0] for pair in pools] + [pair[1] for pair in pools]
    dev = [row for row in rows if row['split'] == 'dev']
    rng.shuffle(dev)
    natural = rng.sample(primary[:512], 48)
    held = {row['id'] for row in natural}
    hard = [row for row in primary if row['id'] not in held
            and row['search']['768']['move'] != row['search']['6144']['move']]
    difficult = rng.sample(hard, 16)
    probe = natural + difficult
    extra = {row['id'] for row in rng.sample(natural, 24) + rng.sample(difficult, 8)}
    return primary, dev, probe, extra


def candidates(row, seed):
    legal = tuple(independent_moves(row['state']))
    if set(legal) != {tuple(move) for move in row['legal']}:
        raise ValueError('C7 parent legal move audit disagreed')
    sources = {}
    for reason, move in (
        ('best_768', row['search']['768']['move']),
        ('best_6144', row['search']['6144']['move']),
        ('historical', row['historical_move']),
    ):
        move = tuple(move)
        if move not in legal:
            raise ValueError('C7 source proposed illegal candidate')
        sources.setdefault(move, []).append(reason)
    rng = random.Random(f"{seed}:{row['id']}")
    rest = sorted(set(legal) - sources.keys())
    for move in rng.sample(rest, min(4 - len(sources), len(rest))):
        sources[move] = ['seeded_random']
    return sources


def child_search(parent, state, model, portable, budget, deadline):
    terminal = independent_outcome(state)
    if terminal is not None:
        return {'q': terminal['winner'] * parent['side'], 'kind': 'direct_terminal',
                'depth': 0, 'nodes': 0, 'seconds': 0., 'pv': [], 'raw_child': None,
                'bound': 'independent_rule', 'terminal': terminal}
    p = Position.from_dict(state)
    result = search_turn(p, model, budget, 30, lambda: time.time() >= deadline)
    if result['stop_reason'] in ('time_budget', 'cancelled') or not result['completed_depth']:
        return {'bound': 'unavailable', 'depth': result['completed_depth'], 'nodes': result['nodes'],
                'seconds': result['seconds'], 'stop': result['stop_reason']}
    q, kind, error = search_target(state, result, portable)
    if result['nodes'] > budget or state['side'] != -parent['side']:
        raise ValueError('C7 child budget or side invariant failed')
    return {'q': -q, 'kind': kind, 'depth': result['completed_depth'], 'nodes': result['nodes'],
            'seconds': result['seconds'], 'pv': result['pv'], 'raw_child': result['value'],
            'bound': 'exact_at_completed_child_depth', 'stop': result['stop_reason'], 'verify_error': error,
            'last_completed_nodes': result['iterations'][-1]['cumulative_nodes']}


def audit_pairs(choices, delta):
    pairs = []
    for i, j in combinations(range(len(choices)), 2):
        left, right = choices[i]['search'], choices[j]['search']
        if 'q' not in left['6144'] or 'q' not in right['6144']:
            continue
        difference = left['6144']['q'] - right['6144']['q']
        if abs(difference) < delta:
            continue
        sign = 1 if difference > 0 else -1
        checked = '12288' in left and '12288' in right
        verified = None
        if checked and 'q' in left['12288'] and 'q' in right['12288']:
            verified = sign * (left['12288']['q'] - right['12288']['q']) >= delta
        learnable = any(item['6144']['kind'] != 'direct_terminal' for item in (left, right))
        pairs.append({'better': i if sign > 0 else j, 'worse': j if sign > 0 else i,
                      'gap': abs(difference), 'checked_12288': checked, 'verified_12288': verified,
                      'learnable': learnable, 'use': learnable and (not checked or verified is True)})
    return pairs


def lane(root, item, rows, cfg, bindings, deadline, cpu):
    os.sched_setaffinity(0, {cpu})
    fast, portable = evaluators(root, bindings)
    model, checker = fast['H0'], portable['H0']
    result = []
    for row, check in rows:
        path = item / ('root-' + row['id'].replace(':', '-') + ('.verify.json' if check else '.json'))
        if path.exists():
            result.append(read(path))
            continue
        if time.time() >= deadline:
            break
        parent = row['state']
        original = item / ('root-' + row['id'].replace(':', '-') + '.json')
        cached = read(original) if check and original.is_file() else None
        children = []
        for index, (move, reasons) in enumerate(candidates(row, cfg['seed']).items()):
            state = independent_play(parent, move)
            terminal = independent_outcome(state)
            if cached is not None:
                child = cached['children'][index]
                if child['move'] != list(move) or child['state'] != state:
                    raise ValueError('C7 probe cache candidate identity changed')
                matched = dict(child['search'])
                budgets = (12288,)
            else:
                matched = {}
                budgets = (768, 6144, 12288) if check else (768, 6144)
            for budget in budgets:
                matched[str(budget)] = child_search(parent, state, model, checker, budget, deadline)
            children.append({'move': list(move), 'sources': reasons, 'state': state,
                             'family': _family(Position.from_dict(state)), 'terminal': terminal,
                             'capture': bool(parent['board'][move[1]]),
                             'static_wld_child': None if terminal else checker.predict(observation(Position.from_dict(state))),
                             'search': matched})
        output = {**row, 'children': children, 'pairs': audit_pairs(children, cfg['delta'])}
        if not any(s.get('stop') == 'cancelled' for child in children for s in child['search'].values()):
            _write(path, output)
        result.append(output)
    return result


def add_history(root, rows, c6):
    source = read(_binding(root, c6['c5_production']))
    games = {row['id']: row for row in read_jsonl(_binding(root, source['game_index']))}
    by_game = defaultdict(list)
    for row in rows:
        by_game[row['game_id']].append(row)
    for game_id, members in by_game.items():
        ref = games[game_id]['game']
        log = read(_binding(root, ref))['log']
        for row in members:
            ply = row['state']['ply']
            row['historical_move'] = log['moves'][ply]['move']
            row['history_ref'] = ref
            row['historical_game_plies'] = len(log['moves'])


def summarise(rows):
    pairs = [pair for row in rows for pair in row['pairs']]
    bins = Counter()
    nodes = Counter()
    for row in rows:
        bins[f"split_{row['split']}"] += 1
        bins[f"wdl_{'WLD'[row['z'].index(1)]}"] += 1
        bins['children'] += len(row['children'])
        bins['static_draw_above_0.9'] += row['static_wld'][2] > .9
        bins['static_abs_value_below_0.01'] += abs(row['v0']) < .01
        bins['q6144_abs_below_0.01'] += abs(row['search']['6144']['q']) < .01
        bins['best_changed'] += row['search']['768']['move'] != row['search']['6144']['move']
        for child in row['children']:
            bins['immediate_terminal'] += child['terminal'] is not None
            for budget, search in child['search'].items():
                nodes[budget] += search['nodes']
                bins[f"{budget}_{search['bound']}"] += 1
    return {'roots': len(rows), 'games': len({row['game_id'] for row in rows}),
            'counts': dict(bins), 'nodes': dict(nodes), 'deep_gap_pairs': len(pairs),
            'pairs_eligible': sum(pair['use'] for pair in pairs),
            'pairs_checked_12288': sum(pair['checked_12288'] for pair in pairs),
            'pairs_stable_12288': sum(pair['verified_12288'] is True for pair in pairs)}


def labels(root, base, cfg, run, probe_only):
    start = time.time()
    c6 = read(_binding(root, cfg['c6_config']))
    labelled = read(_binding(root, cfg['c6_labels']))
    rows = list(read_jsonl(_binding(root, labelled['rows'])))
    train, dev, probe, extra = selection(rows, cfg['seed'])
    out = base / 'labels'
    cache = out / 'shards'
    cache.mkdir(parents=True, exist_ok=True)
    phase = 'probe' if probe_only else 'full'
    path = out / f'{phase}.json'
    if path.exists():
        receipt = read(path)
        _binding(root, receipt['rows'])
        return receipt
    if probe_only:
        wanted = probe
    else:
        previous = read(out/'probe.json')
        if not previous['passed']:
            raise ValueError('C7 labeling requires verified probe')
        estimate = (previous['wall_seconds'] - previous['setup_seconds']) * 20
        large = estimate < cfg['label_slice_seconds'] and time.time()+estimate+10800 < run['deadline']
        wanted = train + dev if large else train[:512] + dev[:128]
        print('C7 frozen full dimensions', len(wanted), 'projected label seconds', round(estimate), flush=True)
    add_history(root, wanted, c6)
    cpus = cfg['workers']
    tasks = [(row, row['id'] in extra) for row in wanted]
    deadline = min(run['deadline'] - cfg['confirmation_reserve_seconds'], start + cfg['label_slice_seconds'])
    parent = read(_binding(root, c6['parent']))
    setup = time.time()-start
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        jobs = [pool.submit(lane, root, cache, tasks[i::len(cpus)], cfg, {'H0': parent['model']}, deadline, cpu)
                for i, cpu in enumerate(cpus)]
        found = {row['id']: row for job in jobs for row in job.result()}
    if len(found) != len(wanted):
        raise TimeoutError(f'C7 labels incomplete, {len(found)} of {len(wanted)}; shards retained')
    ordered = [found[row['id']] for row in wanted]
    exclusions = {}
    usable = []
    occupied = set()
    for row in ordered:
        if row['split'] != 'train':
            continue
        occupied.update([row['family'], *(child['family'] for child in row['children'])])
    for row in ordered:
        if any('q' not in c['search'][n] for c in row['children'] for n in ('768', '6144')):
            exclusions[row['id']] = 'paired_search_unavailable'
        elif row['split'] == 'dev' and occupied.intersection([row['family'], *(c['family'] for c in row['children'])]):
            exclusions[row['id']] = 'child_or_parent_mirror_intersection'
        else:
            usable.append(row)
    output = out / f'{phase}-roots.jsonl'
    write_rows(output, ordered)
    report = {'passed': bool(usable) and (not probe_only or not exclusions), 'rows': bound(root, output),
              'phase': phase, 'source': cfg['c6_labels'], 'setup_seconds': setup, 'wall_seconds': time.time()-start,
              'design': {'train_requested': sum(r['split'] == 'train' for r in wanted),
                         'dev_requested': sum(r['split'] == 'dev' for r in wanted),
                         'probe_difficult': [row['id'] for row in probe[48:]],
                         'verification_roots': sorted(extra)},
              'excluded': exclusions, 'all': summarise(ordered), 'usable': summarise(usable)}
    _write(path, report)
    return report
