"""Deterministic independent-game splits and nested density comparisons."""
from collections import Counter, defaultdict, deque
import math
import random

from .c4_sampling import LABELS, apportioned

DENSITIES = (1024, 768, 512, 384, 256, 192)


def game_stratum(game):
    return game['opponent'], game['ending']['winner'] == 0, game['h0_color']


def split_components(games, components, dev_fraction, seed):
    by_id = {game['id']: game for game in games}
    if {game for group in components.values() for game in group} != set(by_id):
        raise ValueError('C5 components must cover the eligible games')
    counts = Counter(map(game_stratum, by_id.values()))
    targets = apportioned(counts, round(len(by_id) * dev_fraction))
    current = Counter()
    output = {}
    order = sorted(components)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda name: -len(components[name]))
    for component in order:
        group = components[component]
        strata = Counter(game_stratum(by_id[name]) for name in group)
        delta = sum((n ** 2 + 2 * n * (current[key] - targets[key])) / max(1, targets[key])
                    for key, n in strata.items())
        split = 'dev' if delta < 0 else 'train'
        if split == 'dev':
            current.update(strata)
        output.update({name: (component, split) for name in group})
    if len({split for _, split in output.values()}) != 2:
        raise ValueError('C5 experience has no independent train/dev partition')
    return output


def select_games(training, seed):
    """Find equal roots and nearly equal game-strata proportions, then nest pools."""
    strata = defaultdict(list)
    for game in training:
        if game['board_families'] >= 10:
            strata[game_stratum(game)].append(game)
    rng = random.Random(seed)
    for group in strata.values():
        group.sort(key=lambda game: game['id'])
        rng.shuffle(group)
    counts = {key: len(group) for key, group in strata.items()}
    if not counts:
        raise ValueError('C5 has no game with 10 distinct roots')
    for total in DENSITIES:
        quotas = {depth: apportioned(counts, total * 10 // depth) for depth in (10, 20, 40)}
        for depths in ((40, 20, 10), (20, 10)):
            if any(quotas[larger][key] > quotas[smaller][key]
                   for larger, smaller in zip(depths, depths[1:]) for key in strata):
                continue
            if any(sum(g['board_families'] >= depth for g in group) < quotas[depth][key]
                   for depth in depths for key, group in strata.items()):
                continue
            selected = {f'D{depth}': [] for depth in depths}
            for key, pool in strata.items():
                group = []
                for depth in depths:
                    wanted = quotas[depth][key] - len(group)
                    if wanted < 0:
                        raise ValueError('C5 distinct slot rounding prevents nesting')
                    used = {g['id'] for g in group}
                    options = [g for g in pool if g['id'] not in used and g['board_families'] >= depth]
                    group.extend(options[:wanted])
                    selected[f'D{depth}'].extend(g['id'] for g in group)
            if any(len(ids) != total * 10 // int(name[1:])
                   for name, ids in selected.items()):
                raise ValueError('C5 selected game quotas do not match the density contract')
            sizes = Counter(game_stratum(game) for game in training if game['id'] in selected['D20'])
            wanted = apportioned(sizes, len(selected['D20']) // 2)
            selected['D20-small'] = []
            for key, pool in strata.items():
                members = [g for g in pool if g['id'] in selected['D20']]
                rng.shuffle(members)
                selected['D20-small'].extend(row['id'] for row in members[:wanted[key]])
            return selected
    raise ValueError('C5 D10 and D20 cannot share a feasible game mix and retained-root budget')


def representative_order(rows, count, seed):
    """Prioritize spaced roots while retaining exact counters and a nested order."""
    by_family = {}
    for row in rows:
        by_family.setdefault(row['board_family'], []).append(row)
    rng = random.Random(seed)
    pool = [rng.choice(choices) for choices in by_family.values()]
    rng.shuffle(pool)
    if len(pool) < count:
        raise ValueError('C5 retained root minimum is unavailable')
    first = pool.pop()
    chosen = [first]
    distances = [abs(row['position']['ply'] - first['position']['ply']) for row in pool]
    while len(chosen) < count:
        i = max(range(len(pool)), key=distances.__getitem__)
        row = pool.pop(i)
        distances.pop(i)
        chosen.append(row)
        for j, other in enumerate(pool):
            distances[j] = min(distances[j], abs(row['position']['ply'] - other['position']['ply']))
    return chosen


def batch_stream(rows, legacy_wld, steps, count, seed):
    """Use randomized label cycles with a hard per-root cap and logged quota drift."""
    rng = random.Random(seed)
    bins = {key: [] for key in LABELS}
    for i, row in enumerate(rows):
        bins[LABELS[row['target_wld'].index(1)]].append(i)
    total = steps * count
    cap = min(20, max(3, math.ceil(3 * total / len(rows))))
    requested = apportioned(legacy_wld, total)
    capacity = {key: cap * len(pool) for key, pool in bins.items()}
    actual = {key: min(requested[key], capacity[key]) for key in LABELS}
    remaining = total - sum(actual.values())
    if remaining:
        allowed = {key: capacity[key] - actual[key] for key in LABELS}
        if sum(allowed.values()) < remaining:
            raise ValueError('C5 exposure cap cannot support the agreed budget')
        fill = apportioned(allowed, remaining)
        actual = {key: actual[key] + fill[key] for key in LABELS}
    agenda = [key for key in LABELS for _ in range(actual[key])]
    rng.shuffle(agenda)
    decks = {key: deque() for key in LABELS}
    plans = []
    for first in range(0, total, count):
        batch = []
        for key in agenda[first:first+count]:
            deck = decks[key]
            if not deck:
                shuffled = bins[key].copy()
                rng.shuffle(shuffled)
                deck.extend(shuffled)
            batch.append(deck.popleft())
        plans.append(batch)
    visits = Counter(i for batch in plans for i in batch)
    seen = len(visits)
    if seen < math.ceil(0.90 * len(rows)) or max(visits.values()) > cap:
        raise ValueError('C5 minimum root coverage or exposure cap missed')
    by_game = Counter()
    for idx, n in visits.items():
        by_game[rows[idx]['game_id']] += n
    games = set(row['game_id'] for row in rows)
    estimates = {'retained_roots': len(rows), 'covered_roots': seen, 'max_exposure': max(visits.values()),
                 'cap': cap, 'retained_games': len(games), 'covered_games': len(by_game),
                 'requested_wld': requested, 'actual_wld': actual,
                 'exposure_histogram': dict(Counter(visits.get(i, 0) for i in range(len(rows)))),
                 'effective_roots': total ** 2 / sum(n ** 2 for n in visits.values()),
                 'effective_games': total ** 2 / sum(n ** 2 for n in by_game.values())}
    return plans, estimates
