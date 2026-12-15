"""Audit self-play exposure and build matched and lower-draw C4 sample plans."""
from collections import Counter, defaultdict, deque
import math
import random

LABELS = ('W', 'L', 'D')


def strata(row):
    return row['opponent'], row['side'], row['phase']


def candidates(roots, gap):
    """Keep unique board families within each game and space ordinary roots."""
    by_game = defaultdict(list)
    for index, row in enumerate(roots):
        by_game[row['game']].append(index)
    keep = []
    for game in by_game.values():
        families, selected = set(), set()
        for index in sorted(game, key=lambda i: (not roots[i]['tactical'], roots[i]['ply'])):
            row = roots[index]
            if row['family'] in families:
                continue
            nearby = any(ply in selected for ply in range(row['ply'] - gap + 1, row['ply'] + gap))
            if nearby and not row['tactical']:
                continue
            families.add(row['family'])
            selected.add(row['ply'])
            keep.append(index)
    return sorted(keep)


def apportioned(counts, total):
    population = sum(counts.values())
    if not population and total:
        raise ValueError('cannot allocate to an empty exposure stratum')
    exact = {key: count * total / population for key, count in counts.items()} if population else {}
    output = {key: int(value) for key, value in exact.items()}
    order = sorted(exact, key=lambda key: (output[key] - exact[key], key))
    for key in order[:total - sum(output.values())]:
        output[key] += 1
    return output


def balanced_plan(roots, eligible, legacy, *, seed, window_steps, gap=4, low_draw=None):
    """Preserve conditional coverage by label and cycle roots within each game."""
    rng = random.Random(seed)
    groups = defaultdict(lambda: defaultdict(list))
    for index in eligible:
        row = roots[index]
        groups[row['label'], strata(row)][row['game']].append(index)
    by_label = {label: sorted(cell for cell in groups if cell[0] == label) for label in LABELS}
    decks = {}
    last_ply = {}
    results = []
    reports = []
    for start in range(0, len(legacy), window_steps):
        original = legacy[start:start + window_steps]
        cell_counts = Counter((roots[i]['label'], strata(roots[i])) for batch in original for i in batch)
        label_counts = {label: sum(count for (tag, _), count in cell_counts.items() if tag == label)
                        for label in LABELS}
        target = dict(label_counts)
        if low_draw is not None:
            size = sum(label_counts.values())
            draws = round(size * low_draw)
            target = {**apportioned({k: label_counts[k] for k in ('W', 'L')}, size - draws), 'D': draws}
        agenda = []
        for label, total in target.items():
            if total and not by_label[label]:
                raise ValueError(f'no eligible {label} root')
            allocation = apportioned({cell: cell_counts[cell] for cell in cell_counts if cell[0] == label}, total)
            for cell, count in allocation.items():
                agenda.extend([cell] * count)
        rng.shuffle(agenda)
        games = Counter()
        same_game = 0
        fallback = 0
        over_cap = 0
        near_previous = 0
        cursor = 0
        label_games = {label: {game for cell in by_label[label] for game in groups[cell]} for label in LABELS}
        cap = {label: math.ceil(2 * target[label] / len(game_ids)) if game_ids else 0
               for label, game_ids in label_games.items()}
        for legacy_batch in original:
            batch = []
            used = set()
            for requested in agenda[cursor:cursor + len(legacy_batch)]:
                label, wanted = requested
                assigned = requested
                if requested not in groups:
                    def mismatch(cell):
                        return sum(a != b for a, b in zip(cell[1], wanted))
                    assigned = min(by_label[label], key=mismatch)
                    fallback += 1
                choices = list(groups[assigned])
                rng.shuffle(choices)
                game = min(choices, key=lambda key: (games[label, key] >= cap[label], key in used,
                                                      games[label, key]))
                over_cap += games[label, game] >= cap[label]
                same_game += game in used
                key = assigned, game
                if not decks.get(key):
                    order = groups[assigned][game].copy()
                    rng.shuffle(order)
                    decks[key] = deque(order)
                deck = decks[key]
                previous = last_ply.get(game)
                if previous is not None:
                    rotation = next((i for i, index in enumerate(deck)
                                     if abs(roots[index]['ply'] - previous) >= gap), None)
                    if rotation is None:
                        near_previous += 1
                    else:
                        deck.rotate(-rotation)
                index = deck.popleft()
                if previous is not None and rotation is not None:
                    deck.rotate(rotation)
                batch.append(index)
                last_ply[game] = roots[index]['ply']
                used.add(game)
                games[label, game] += 1
            results.append(batch)
            cursor += len(batch)
        reports.append({'legacy': label_counts, 'target': target, 'fallback_cell': fallback,
                        'same_game_in_batch': same_game, 'above_game_cap': over_cap,
                        'near_previous_root': near_previous})
    return results, reports


def exposure(roots, plan):
    visits = Counter(index for batch in plan for index in batch)
    by_game = Counter()
    by_label = Counter()
    mix = Counter()
    for index, count in visits.items():
        row = roots[index]
        by_game[row['game']] += count
        by_label[row['label']] += count
        mix['/'.join(map(str, strata(row)))] += count
    total = sum(visits.values())
    return {'visits': total, 'unique_roots': len(visits), 'games': len(by_game), 'wld': dict(by_label),
            'strata': dict(mix), 'root_repeat_max': max(visits.values(), default=0),
            'game_top10_fraction': sum(n for _, n in by_game.most_common(10)) / total,
            'effective_games': total ** 2 / sum(n ** 2 for n in by_game.values()),
            'game_visits': dict(by_game)}
