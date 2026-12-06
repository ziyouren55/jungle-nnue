"""Build the 50,000-position BrainKing preview from verified audit outputs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import tempfile

from .development import sha256_file
from .label_production import jsonl

SALT = 'brainking-50000-coverage-preview-1'
ELIGIBLE = {'priority', 'regular', 'quiet_reserve'}
TARGET = 50000


def stable(*values):
    return hashlib.sha256(repr((SALT, *values)).encode()).digest()


def players(game):
    return list(game['metadata']['players'].values())


def rating_band(game):
    ratings = [p['displayed_bkr'] for p in players(game)]
    if None in ratings:
        return 'missing'
    return ('both_1800' if min(ratings) >= 1800 else
            'one_1800' if max(ratings) >= 1800 else 'both_below_1800')


def describe(selection, pools, games):
    counts = Counter(r['source_game_id'] for r in selection)
    groups = defaultdict(list)
    for row in selection:
        groups[row['source_game_id']].append(row['ply'])
    for plies in groups.values():
        plies.sort()
    consecutive = sum(sum(b == a + 1 for a, b in zip(plies, plies[1:])) for plies in groups.values())
    player_rows = Counter()
    pair_rows = Counter()
    for game_id, count in counts.items():
        pair = tuple(sorted(p['player_id'] for p in players(games[game_id])))
        player_rows.update({p: count for p in pair})
        pair_rows[pair] += count
    return {
        'rows': len(selection), 'games': len(counts), 'players': len(player_rows),
        'all_eligible_plies_games': sum(count == len(pools[g]) for g, count in counts.items()),
        'median_rows_per_game': median(counts.values()), 'max_rows_per_game': max(counts.values()),
        'consecutive_pairs': consecutive, 'strata': dict(Counter(r['stratum'] for r in selection)),
        'at_most_8_pieces': sum(r['pieces'] <= 8 for r in selection),
        'no_capture_at_least_40': sum(r['no_capture'] >= 40 for r in selection),
        'max_player_rows': max(player_rows.values()), 'max_pair_rows': max(pair_rows.values()),
        'unique_full_state_hashes': len({r['position_sha256'] for r in selection}),
        'unique_board_families': len({r['board_family'] for r in selection}),
        'rating_game_bands': dict(Counter(rating_band(games[g]) for g in counts)),
    }


def select_complete(order, pools, selected, seen, max_extra):
    added = []
    full = []
    for gid in order:
        extra = [r for r in pools[gid] if (gid, r['ply']) not in selected]
        if not extra or len(added) + len(extra) > max_extra:
            continue
        hashes = {r['position_sha256'] for r in extra}
        if len(hashes) != len(extra) or hashes & seen:
            continue
        seen.update(hashes)
        added.extend(extra)
        full.append(gid)
    return added, full


def select_mixed(base, pools, games):
    selected = {(r['source_game_id'], r['ply']): (r, 'base_10000') for r in base}
    seen = {r['position_sha256'] for r in base}
    if len(base) != 10000 or len(seen) != len(base) or len(selected) != len(base):
        raise ValueError('expected 10,000 unique audited base positions')
    full_order = sorted((g for g in pools if len(pools[g]) >= 12), key=lambda g: stable('full', g))
    full_rows, full_games = select_complete(full_order, pools, selected, seen, 15000)
    selected.update({(r['source_game_id'], r['ply']): (r, 'full_game') for r in full_rows})
    picked = defaultdict(list)
    seen_families = set()
    for (gid, ply), (r, _) in selected.items():
        picked[gid].append(ply)
        seen_families.add(r['board_family'])

    def add(row, phase):
        gid, ply = row['source_game_id'], row['ply']
        selected[gid, ply] = row, phase
        seen.add(row['position_sha256'])
        seen_families.add(row['board_family'])
        picked[gid].append(ply)

    rare = sorted((r for pool in pools.values() for r in pool if r['pieces'] <= 8),
                  key=lambda r: (r['pieces'], stable('rare', r['source_game_id'], r['ply'])))
    for row in rare:
        if row['position_sha256'] not in seen:
            add(row, 'small_material')

    # Additional rows are taken one per eligible game per pass. Spread those rows
    # along the game and favor novel families at the same distance from a sample.
    order = sorted(pools, key=lambda g: (games[g]['tier'] != 'priority', stable('spread', g)))
    while len(selected) < TARGET:
        before = len(selected)
        for gid in order:
            candidates = [r for r in pools[gid] if r['position_sha256'] not in seen]
            if not candidates:
                continue
            middle = (pools[gid][0]['ply'] + pools[gid][-1]['ply']) / 2
            row = max(candidates, key=lambda r: (
                min((abs(r['ply'] - p) for p in picked[gid]), default=-abs(r['ply'] - middle)),
                r['board_family'] not in seen_families,
                not r['repeated_board_side_in_game'],
                stable(gid, r['ply']),
            ))
            add(row, 'spread')
            if len(selected) == TARGET:
                break
        if len(selected) == before:
            raise ValueError('not enough unique states for 50,000')
    return selected, full_games


def one_move_den(pools, games, source):
    counts = defaultdict(Counter)
    for gid, pool in pools.items():
        band = rating_band(games[gid])
        moves = source[gid]['moves']
        for row in pool:
            ply = row['ply']
            if not row['den_now'] or ply == len(moves):
                continue
            counts[band]['opportunities_with_recorded_move'] += 1
            if moves[ply][2:] == ('d9' if ply % 2 == 0 else 'd1'):
                counts[band]['took_immediate_den_win'] += 1
            else:
                counts[band]['played_something_else'] += 1
    return counts


def build(audit_dir, source_path, output):
    audit = json.loads((audit_dir / 'summary.json').read_text())
    names = ('games.jsonl', 'observations.jsonl', 'selected-positions.jsonl')
    hashes = {name: sha256_file(audit_dir / name) for name in names}
    if (any(hashes[name] != audit['output_files'][name]['sha256'] for name in names) or
            sha256_file(source_path) != audit['candidate_sha256']):
        raise ValueError('source or audit files differ from the frozen audit')
    games = {g['source_game_id']: g for g in jsonl(audit_dir / 'games.jsonl')}
    source = {g['source_game_id']: g for g in jsonl(source_path)}
    pools = defaultdict(list)
    for row in jsonl(audit_dir / 'observations.jsonl'):
        gid = row['source_game_id']
        if games[gid]['tier'] in ELIGIBLE:
            pools[gid].append(row)
    base = list(jsonl(audit_dir / 'selected-positions.jsonl'))
    if (len(pools) != audit['local_grouping']['unique_games'] or
            any(len(pool) != games[gid]['post16_nonterminal_states'] for gid, pool in pools.items())):
        raise ValueError('incomplete eligible observation inventory')
    old_cap = sum(min(len(pool), 6) for pool in pools.values())
    order = sorted(pools, key=lambda g: stable('all_full', g))
    all_full, _ = select_complete(order, pools, {}, set(), TARGET)
    mixed, full_games = select_mixed(base, pools, games)
    expected = {(r['source_game_id'], r['ply']): r['position_sha256'] for pool in pools.values() for r in pool}
    if (len(mixed) != TARGET or len({r['position_sha256'] for r, _ in mixed.values()}) != TARGET or
            any(expected.get(key) != value[0]['position_sha256'] for key, value in mixed.items()) or
            any((r['source_game_id'], r['ply']) not in mixed for r in base)):
        raise ValueError('preview inventory, uniqueness or audited base differs')
    for gid in full_games:
        if any((gid, row['ply']) not in mixed for row in pools[gid]):
            raise ValueError('one of the selected complete game sections is incomplete')
    index = output / 'preview-50000.csv'
    fields = ['source_game_id', 'ply', 'position_sha256', 'board_family', 'pieces',
              'stratum', 'no_capture', 'local_component', 'selection', 'role']
    with index.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        for key in sorted(mixed, key=lambda item: (int(item[0]), item[1])):
            row, phase = mixed[key]
            writer.writerow({**row, 'local_component': games[key[0]]['local_component'],
                             'selection': phase, 'role': 'unassigned'})
    result = {
        'input_hashes': hashes, 'source_sha256': audit['candidate_sha256'],
        'old_per_game_cap_upper_bound_ignoring_other_filters': old_cap,
        'rating_all_games': dict(Counter(rating_band(g) for g in games.values())),
        'rating_eligible_games': dict(Counter(rating_band(games[g]) for g in pools)),
        'immediate_den_by_displayed_rating': one_move_den(pools, games, source),
        'original_10000': describe(base, pools, games),
        'only_complete_game_sections': describe(all_full, pools, games),
        'mixed_50000': describe([r for r, _ in mixed.values()], pools, games),
        'mixed_phase_counts': dict(Counter(phase for _, phase in mixed.values())),
        'mixed_deliberately_complete_games': len(full_games),
        'mixed_index_sha256': sha256_file(index),
    }
    with (output / 'comparison.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True, help='BrainKing candidate_games.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('the output directory already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix='.brainking-preview-') as temp:
        staged = Path(temp) / 'preview'
        staged.mkdir()
        result = build(args.audit, args.source, staged)
        staged.rename(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
