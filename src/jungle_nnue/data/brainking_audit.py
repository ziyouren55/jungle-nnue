"""Offline BrainKing value audit and unlabeled shortlist, reusing pinned source checks.

Priority measures coverage and observable events, not human playing strength.
No source result is used as a value label or a train/evaluation assignment.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

from .brainking_collector import Page
from .development import sha256_file
from .grouping import GameGroups
from .standard_dataset import family
from ..captures import DENS
from ..engine.game import Game, position_hash
from ..engine.rules import Move, Position, adjudicate, initial_position, legal_moves
from ..engine.verification import replay as independent_replay

SCHEMA = 'jungle-brainking-value-audit-v1'
POLICY = {
    'public_prefix_plies': 16,
    'endgame_max_pieces': 8,
    'capture_window_radius': 2,
    'high_capture_game_min_captures': 4,
    'multiple_capture_choices_min': 2,
    'preview_target': 10000,
    'preview_per_game_cap': 6,
    'preview_min_ply_gap': 3,
    'preview_den_per_game_cap': 2,
    'preview_player_pair_row_cap': 60,
    'preview_player_row_cap': 400,
    'preview_shares': {'capture': .4, 'den': .2, 'endgame': .2, 'quiet': .2},
    'preview_board_counter_buckets': {'ply': 50, 'no_capture': 20},
    'seed': 'brainking-value-audit-2026-12-06-v1',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_square(text):
    if not re.fullmatch('[a-g][1-9]', text):
        raise ValueError('invalid BrainKing coordinate')
    return (9 - int(text[1])) * 7 + ord(text[0]) - ord('a')


def page_text(text):
    page = Page(text)
    # Flush HTMLParser's buffered text, including bare ampersands in names at EOF.
    page.close()
    return page.text


def source_metadata(raw):
    """Read displayed players/BKR, last-move year and explicit result spans only."""
    text = raw.decode('utf-8-sig')
    section = re.search(r'<div\b[^>]*id=["\']game-info-section["\'][^>]*>(.*?)</div>', text, re.S | re.I)
    if section is None:
        raise ValueError('missing source game-info-section')
    header = page_text(section[1])
    game_id = re.search(r'Game ID:\s*(\d+)\b', header)
    if game_id is None:
        raise ValueError('missing source Game ID')
    players = {}
    pattern = r'<a\b[^>]*href=["\'](?:/en/)?Profile\?u=(\d+)["\'][^>]*>(.*?)</a>(.*?)</table>'
    for match in re.finditer(pattern, text, re.S | re.I):
        color = re.search(r'\(\s*(white|black)\s*,\s*([^)]*)\)', page_text(match[3]), re.I)
        if color is None:
            continue
        name = page_text(match[2])
        rating = color[2].strip()
        key = color[1].lower()
        if key in players:
            raise ValueError('ambiguous displayed player color')
        players[key] = {'player_id': match[1], 'name': name,
                        'displayed_bkr': int(rating) if rating.isdigit() else None}
    statements = [page_text(s) for s in re.findall(
        r'<span\b[^>]*class=["\']hilite["\'][^>]*>(.*?)</span>', section[1], re.S | re.I)]
    result_text = ' '.join(statements)
    reasons = [(r'timed out', 'timeout'), (r'resigned the game', 'resignation'),
               (r'entered opponent.?s lair', 'den_entry'), (r'lost all pieces', 'all_pieces_lost'),
               (r'Players agreed to a draw', 'agreed_draw'),
               (r'The game was finished as a draw', 'finished_draw')]
    matched = [name for pattern, name in reasons if re.search(pattern, result_text, re.I)]
    if len(matched) > 1:
        raise ValueError('conflicting source result reasons')
    winners = [s[:-len(' is the winner.')] for s in statements if s.endswith(' is the winner.')]
    if len(winners) > 1:
        raise ValueError('multiple source winners')
    winner = winners[0] if winners else None
    winner_colors = [c for c, p in players.items() if p['name'] == winner]
    years = [int(y) for y in re.findall(r'Last move:\s*\d{1,2}\.\s+[A-Za-z]+\s+(\d{4})', page_text(text))]
    return {'source_game_id': game_id[1], 'players': players,
            'termination': matched[0] if matched else 'unknown', 'result_statements': statements,
            'source_winner_name': winner,
            'source_winner_color': winner_colors[0] if len(winner_colors) == 1 else None,
            'last_move_year': max(years) if years else None}


def position_features(position):
    moves = legal_moves(position)
    if adjudicate(position, moves) is not None:
        raise ValueError('terminal states are not audit candidates')
    captures = sum(bool(position.board[m.target]) for m in moves)
    den_now = any(m.target == DENS[-position.side] for m in moves)
    # A den is only reachable from its three neighboring squares; avoid generating
    # every opponent move when none of those squares contains an attacker.
    den = DENS[position.side]
    neighbors = (den - 7, den - 1, den + 1) if den == 59 else (den + 7, den - 1, den + 1)
    den_opponent = False
    if any(position.board[s] * position.side < 0 for s in neighbors):
        other = Position(position.board, -position.side, position.ply, position.no_capture, position.rules)
        den_opponent = any(m.target == den for m in legal_moves(other))
    return {'pieces': sum(bool(v) for v in position.board), 'legal_captures': captures,
            'den_now': den_now, 'opponent_den_if_to_move': den_opponent}


def analyze_game(entry):
    game = Game(initial_position())
    capture_plies, capture_sides = [], Counter()
    for ply, text in enumerate(entry['moves'], 1):
        move = Move(source_square(text[:2]), source_square(text[2:]))
        if game.position.board[move.target]:
            capture_plies.append(ply)
            capture_sides[str(game.position.side)] += 1
        game.push(move)
    outcome = adjudicate(game.position)
    rows, seen_board_side = [], set()
    for position in game.positions[POLICY['public_prefix_plies'] + 1:]:
        if adjudicate(position) is not None:
            continue
        features = position_features(position)
        key = (position.board, position.side)
        repeated = key in seen_board_side
        seen_board_side.add(key)
        near_capture = any(abs(position.ply - ply) <= POLICY['capture_window_radius'] for ply in capture_plies)
        if features['den_now'] or features['opponent_den_if_to_move']:
            stratum = 'den'
        elif features['pieces'] <= POLICY['endgame_max_pieces']:
            stratum = 'endgame'
        elif near_capture or features['legal_captures'] >= POLICY['multiple_capture_choices_min']:
            stratum = 'capture'
        else:
            stratum = 'quiet'
        rows.append({'source_game_id': entry['source_game_id'], 'ply': position.ply,
                     'no_capture': position.no_capture, 'position_sha256': position_hash(position),
                     'board_family': family(position), 'stratum': stratum,
                     'near_played_capture': near_capture, 'repeated_board_side_in_game': repeated,
                     **features})
    signals = []
    if len(capture_plies) >= POLICY['high_capture_game_min_captures']:
        signals.append('captures_ge4')
    if any(r['pieces'] <= POLICY['endgame_max_pieces'] for r in rows):
        signals.append('endgame_le8')
    if any(r['legal_captures'] >= POLICY['multiple_capture_choices_min'] for r in rows):
        signals.append('multiple_capture_choices')
    if any(r['den_now'] or r['opponent_den_if_to_move'] for r in rows):
        signals.append('den_opportunity')
    tier = ('no_post16_states' if not rows else 'priority' if signals else
            'regular' if capture_plies else 'quiet_reserve')
    summary = {'plies': len(game.moves), 'captures': len(capture_plies),
               'capture_plies': capture_plies, 'captures_by_target_side': dict(capture_sides),
               'first_capture_ply': capture_plies[0] if capture_plies else None,
               'final_pieces': sum(bool(v) for v in game.position.board),
               'max_no_capture': max(p.no_capture for p in game.positions),
               'target_outcome': None if outcome is None else outcome.to_dict(),
               'post16_nonterminal_states': len(rows),
               'repeated_board_side_rows': sum(r['repeated_board_side_in_game'] for r in rows),
               'unique_board_families': len({r['board_family'] for r in rows}),
               'priority_signals': signals, 'tier': tier}
    return summary, game, rows


def choose_preview(rows, tiers, target=None, participants=None):
    """Deterministic event strata and round-robin games, with spacing and caps."""
    target = POLICY['preview_target'] if target is None else target
    pools = {name: defaultdict(list) for name in POLICY['preview_shares']}
    for row in rows:
        if tiers[row['source_game_id']] in ('priority', 'regular', 'quiet_reserve'):
            pools[row['stratum']][row['source_game_id']].append(row)
    stable = lambda value: digest([POLICY['seed'], value])
    for games in pools.values():
        for gid in games:
            games[gid].sort(key=lambda r: (r['repeated_board_side_in_game'], stable([gid, r['ply']])))
    selected, used, game_counts, den_counts = [], set(), Counter(), Counter()
    game_plies = defaultdict(list)
    offsets = defaultdict(int)
    player_counts, pair_counts = Counter(), Counter()
    participants = participants or {}

    def take(name, count):
        games = pools[name]
        ordered = sorted(games, key=lambda g: (tiers[g] != 'priority', stable(g)))
        added = 0
        while added < count:
            progress = False
            for gid in ordered:
                if game_counts[gid] >= POLICY['preview_per_game_cap']:
                    continue
                if name == 'den' and den_counts[gid] >= POLICY['preview_den_per_game_cap']:
                    continue
                players = tuple(sorted(set(participants.get(gid, ()))))
                if (len(players) == 2 and pair_counts[players] >= POLICY['preview_player_pair_row_cap'] or
                        any(player_counts[p] >= POLICY['preview_player_row_cap'] for p in players)):
                    continue
                offset_key = (name, gid)
                while offsets[offset_key] < len(games[gid]):
                    row = games[gid][offsets[offset_key]]
                    offsets[offset_key] += 1
                    key = (row['board_family'], row['ply'] // 50, row['no_capture'] // 20)
                    if key in used or any(abs(row['ply'] - p) < POLICY['preview_min_ply_gap'] for p in game_plies[gid]):
                        continue
                    selected.append(row)
                    used.add(key)
                    game_counts[gid] += 1
                    den_counts[gid] += name == 'den'
                    game_plies[gid].append(row['ply'])
                    player_counts.update(players)
                    if len(players) == 2:
                        pair_counts[players] += 1
                    added += 1
                    progress = True
                    break
                if added == count:
                    break
            if not progress:
                break
        return added

    # Reserve scarce small-material states before abundant capture windows consume
    # their games' spacing and per-game allowances.
    for name in ('endgame', 'den', 'capture', 'quiet'):
        take(name, int(target * POLICY['preview_shares'][name]))
    for name in POLICY['preview_shares']:
        take(name, target - len(selected))
    return sorted(selected, key=lambda r: (int(r['source_game_id']), r['ply']))


def distribution(values):
    values = sorted(values)
    if not values:
        return {'count': 0}
    return {'count': len(values), 'min': values[0], 'p25': values[int((len(values) - 1) * .25)],
            'median': statistics.median(values), 'p75': values[int((len(values) - 1) * .75)],
            'p90': values[int((len(values) - 1) * .9)], 'max': values[-1],
            'mean': statistics.mean(values)}


def bins(values, bounds):
    result = Counter({name: 0 for _, name in bounds})
    for value in values:
        for maximum, name in bounds:
            if value <= maximum:
                result[name] += 1
                break
    return dict(result)


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def load_baseline(root, base, evidence_path):
    evidence = json.loads(evidence_path.read_text())
    if sha256_file(base / 'candidate_games.jsonl') != evidence['candidate_sha256']:
        raise ValueError('candidate snapshot differs from pinned source inspection')
    detail_path = root / evidence['inspection_output']
    if sha256_file(detail_path) != evidence['inspection_output_sha256']:
        raise ValueError('source inspection details changed')
    for name, sha in evidence['replay_code_sha256'].items():
        if sha256_file(root / name) != sha:
            raise ValueError('source replay implementation changed: ' + name)
    details = [json.loads(line) for line in detail_path.read_text().splitlines()]
    records = {d['source_game_id']: d for d in details}
    if len(records) != len(details) or len(records) != evidence['rows']:
        raise ValueError('source inspection inventory differs')
    return evidence, records


def player_summary(games):
    appearances = Counter(p['player_id'] for g in games for p in g['metadata']['players'].values())
    pairs = Counter(tuple(sorted(p['player_id'] for p in g['metadata']['players'].values()))
                    for g in games if len(g['metadata']['players']) == 2)
    return {'unique_players': len(appearances), 'top20_appearances': appearances.most_common(20),
            'top1_game_fraction': max(appearances.values(), default=0) / len(games) if games else 0,
            'games_involving_top5': sum(any(p['player_id'] in dict(appearances.most_common(5))
                                          for p in g['metadata']['players'].values()) for g in games),
            'unique_player_pairs': len(pairs), 'top10_pairs': pairs.most_common(10)}


def run(root, base, evidence_path, output):
    start = time.perf_counter()
    if output.exists():
        raise ValueError('preserve existing audit output; choose a new directory')
    evidence, prior = load_baseline(root, base, evidence_path)
    candidate_before = sha256_file(base / 'candidate_games.jsonl')
    entries = [json.loads(line) for line in (base / 'candidate_games.jsonl').read_text().splitlines()]
    if len(entries) != len(prior) or {e['source_game_id'] for e in entries} != set(prior):
        raise ValueError('candidate/source-inspection IDs differ')
    output.mkdir(parents=True)
    games, observations, replay_by_id, entries_by_id = [], [], {}, {}
    graph, exact_sequences = GameGroups(), {}
    raw_verified = 0
    for index, entry in enumerate(sorted(entries, key=lambda e: int(e['source_game_id']))):
        gid = entry['source_game_id']
        entries_by_id[gid] = entry
        baseline = prior[gid]
        if entry['plies'] != len(entry['moves']) or entry['plies'] != baseline['plies']:
            raise ValueError('source move count changed')
        path = (base / entry['raw_path']).resolve()
        if not path.is_relative_to(base):
            raise ValueError('source raw path escapes archive')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['raw_sha256']:
            raise ValueError('source raw bytes changed: ' + gid)
        raw_verified += 1
        metadata = source_metadata(raw)
        if metadata['source_game_id'] != gid:
            raise ValueError('raw metadata Game ID differs')
        record = {'source_game_id': gid, 'source_url': entry['source_url'],
                  'raw_sha256': entry['raw_sha256'], 'metadata': metadata,
                  'source_replay_status': baseline['status'], 'plies': entry['plies'],
                  'role': 'unassigned', 'ready_for_training': False}
        if baseline['status'] != 'full_target_replay_legal' or baseline['issues']:
            record.update(tier='quarantine', failure=baseline.get('failure'), source_issues=baseline['issues'])
        else:
            metrics, game, rows = analyze_game(entry)
            if (metrics['post16_nonterminal_states'] != baseline['post16_nonterminal_states'] or
                    metrics['target_outcome'] != baseline['target_outcome'] or
                    baseline['final_board_matches_raw'] is not True):
                raise ValueError('fresh replay differs from pinned source checks: ' + gid)
            record.update(metrics)
            sequence = digest(entry['moves'])
            if sequence in exact_sequences:
                record.update(tier='duplicate_moves', duplicate_of=exact_sequences[sequence])
            else:
                exact_sequences[sequence] = gid
            observations.extend(rows)
            replay_by_id[gid] = game
            for row in rows:
                graph.add(gid, row['board_family'])
        games.append(record)
        if (index + 1) % 500 == 0:
            print(json.dumps({'audited_games': index + 1, 'candidate_states': len(observations)}), flush=True)
    components = graph.components()
    memberships = {gid: group for group, members in components.items() for gid in members}
    for game in games:
        game['local_component'] = memberships.get(game['source_game_id'])
    tiers = {g['source_game_id']: g['tier'] for g in games}
    participants = {g['source_game_id']: [p['player_id'] for p in g['metadata']['players'].values()] for g in games}
    selected = choose_preview(observations, tiers, participants=participants)
    selected_ids = {r['source_game_id'] for r in selected}
    compatible = [g for g in games if g['tier'] != 'quarantine']
    eligible = [g for g in games if g['tier'] in ('priority', 'regular', 'quiet_reserve')]
    by_id = {g['source_game_id']: g for g in games}
    # Verify full saved histories from distinct preview strata/tier/termination
    # combinations. This uses the independent all-target rule implementation.
    sample = {}
    for row in selected:
        g = by_id[row['source_game_id']]
        key = (row['stratum'], g['tier'], g['metadata']['termination'])
        sample.setdefault(key, g['source_game_id'])
    audit_ids = sorted(set(sample.values()), key=int)
    for gid in audit_ids:
        independent_replay(replay_by_id[gid].to_dict())
    selected_positions = []
    for row in selected:
        gid = row['source_game_id']
        selected_positions.append({**row, 'schema': 'jungle-brainking-audit-position-v1',
                                   'position': replay_by_id[gid].positions[row['ply']].to_dict(),
                                   'local_component': memberships[gid], 'role': 'unassigned',
                                   'ready_for_training': False, 'label': None})
    selected_games = []
    for gid in sorted(selected_ids, key=int):
        entry = entries_by_id[gid]
        selected_games.append({**by_id[gid], 'schema': 'jungle-brainking-audit-game-v1',
                               'initial': initial_position().to_dict(), 'source_moves': entry['moves'],
                               'moves': [move.to_list() for move in replay_by_id[gid].moves],
                               'selected_plies': [r['ply'] for r in selected if r['source_game_id'] == gid]})
    write_jsonl(output / 'games.jsonl', games)
    write_jsonl(output / 'observations.jsonl', observations)
    write_jsonl(output / 'selected-games.jsonl', selected_games)
    write_jsonl(output / 'selected-positions.jsonl', selected_positions)
    selected_counts = Counter(r['source_game_id'] for r in selected)
    with (output / 'review.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        columns = ['source_game_id', 'source_url', 'tier', 'plies', 'captures', 'final_pieces',
                   'post16_nonterminal_states', 'repeated_board_side_rows', 'priority_signals',
                   'source_termination', 'last_move_year', 'white_player_id', 'white_name',
                   'white_displayed_bkr', 'black_player_id', 'black_name', 'black_displayed_bkr',
                   'selected_rows', 'local_component']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for game in games:
            row = {k: game.get(k) for k in columns[:8]}
            row.update(priority_signals='|'.join(game.get('priority_signals', [])),
                       source_termination=game['metadata']['termination'], last_move_year=game['metadata']['last_move_year'],
                       selected_rows=selected_counts[game['source_game_id']], local_component=game['local_component'])
            for color in ('white', 'black'):
                row.update({color + '_' + k: v for k, v in game['metadata']['players'].get(color, {}).items()})
            writer.writerow(row)
    for tier in ('quarantine', 'no_post16_states', 'duplicate_moves', 'priority', 'regular', 'quiet_reserve'):
        (output / (tier + '-game-ids.txt')).write_text(''.join(g['source_game_id'] + '\n' for g in games if g['tier'] == tier))
    if sha256_file(base / 'candidate_games.jsonl') != candidate_before:
        raise ValueError('candidate snapshot changed during audit')
    lengths = [g['plies'] for g in games]
    results_by_length = defaultdict(Counter)
    for game in games:
        group = next(name for bound, name in ((16, '1-16'), (30, '17-30'), (60, '31-60'),
                                              (100, '61-100'), (200, '101-200'), (10000, '201+')) if game['plies'] <= bound)
        results_by_length[group][game['metadata']['termination']] += 1
    scenarios = {}
    for name, predicate in {
        'compatible_post16': lambda g: g['post16_nonterminal_states'] > 0,
        'priority_only': lambda g: g['tier'] == 'priority',
        'drop_all_timeouts': lambda g: g['post16_nonterminal_states'] > 0 and g['metadata']['termination'] != 'timeout',
        'require_31_plies': lambda g: g['plies'] >= 31,
        'require_61_plies': lambda g: g['plies'] >= 61,
        'require_4_captures': lambda g: g['captures'] >= 4,
        'both_displayed_bkr_ge1600': lambda g: g['post16_nonterminal_states'] > 0 and len(g['metadata']['players']) == 2 and all(
            (p['displayed_bkr'] or 0) >= 1600 for p in g['metadata']['players'].values()),
        'both_displayed_bkr_ge1800': lambda g: g['post16_nonterminal_states'] > 0 and len(g['metadata']['players']) == 2 and all(
            (p['displayed_bkr'] or 0) >= 1800 for p in g['metadata']['players'].values()),
    }.items():
        kept = [g for g in compatible if g['tier'] != 'duplicate_moves' and predicate(g)]
        scenarios[name] = {'games': len(kept), 'observations': sum(g['post16_nonterminal_states'] for g in kept),
                           'no_capture_den_games': sum(g['captures'] == 0 and g['target_outcome'] is not None and
                                                       g['target_outcome']['reason'] == 'den' for g in kept)}
    summary = {'schema': SCHEMA, 'observed_utc': datetime.now(timezone.utc).isoformat(), 'policy': POLICY,
               'input': str(base.relative_to(root)), 'candidate_sha256': candidate_before,
               'baseline_evidence': str(evidence_path.relative_to(root)),
               'baseline_evidence_sha256': sha256_file(evidence_path),
               'baseline_inspection_output_sha256': evidence['inspection_output_sha256'],
               'checks': {'raw_hashes_verified': raw_verified, 'compatible_full_replays': len(compatible),
                          'fresh_replay_matches_baseline': True, 'independent_full_replay_game_ids': audit_ids,
                          'both_displayed_players_parsed': sum(len(g['metadata']['players']) == 2 for g in games),
                          'both_displayed_names_nonempty': sum(len(g['metadata']['players']) == 2 and all(p['name'] for p in g['metadata']['players'].values()) for g in games),
                          'source_winner_color_parsed': sum(g['metadata']['source_winner_color'] is not None for g in games)},
               'games': len(games), 'plies': sum(lengths), 'length': distribution(lengths),
               'length_by_termination': dict(results_by_length),
               'source_termination': Counter(g['metadata']['termination'] for g in games),
               'source_last_move_year': Counter(str(g['metadata']['last_move_year']) for g in games),
               'source_winner_color': Counter(str(g['metadata']['source_winner_color']) for g in games),
               'displayed_bkr': distribution([p['displayed_bkr'] for g in games for p in g['metadata']['players'].values() if p['displayed_bkr'] is not None]),
               'players': player_summary(games), 'tiers': Counter(tiers.values()),
               'tier_observations': {tier: sum(g.get('post16_nonterminal_states', 0) for g in games if g['tier'] == tier) for tier in set(tiers.values())},
               'compatible_game_captures': bins([g['captures'] for g in compatible], ((0, '0'), (3, '1-3'), (7, '4-7'), (15, '8-15'))),
               'compatible_no_capture_games': sum(g['captures'] == 0 for g in compatible),
               'compatible_no_capture_den_games': sum(g['captures'] == 0 and g['target_outcome'] is not None and g['target_outcome']['reason'] == 'den' for g in compatible),
               'priority_signals': Counter(s for g in compatible for s in g['priority_signals']),
               'post16_observations': len(observations),
               'state_material': bins([r['pieces'] for r in observations], ((4, '1-4'), (8, '5-8'), (12, '9-12'), (16, '13-16'))),
               'state_strata': Counter(r['stratum'] for r in observations),
               'state_no_capture': bins([r['no_capture'] for r in observations], ((9, '0-9'), (39, '10-39'), (99, '40-99'), (199, '100-199'))),
               'unique_complete_markov_state_hashes': len({r['position_sha256'] for r in observations}),
               'unique_board_families': len({r['board_family'] for r in observations}),
               'within_game_board_side_repeat_rows': sum(r['repeated_board_side_in_game'] for r in observations),
               'local_grouping': graph.report(), 'filter_scenarios': scenarios,
               'preview': {'rows': len(selected), 'games': len(selected_ids),
                           'strata': Counter(r['stratum'] for r in selected),
                           'tier_games': Counter(tiers[g] for g in selected_ids),
                           'per_game': distribution(list(Counter(r['source_game_id'] for r in selected).values())),
                           'material': bins([r['pieces'] for r in selected], ((4, '1-4'), (8, '5-8'), (12, '9-12'), (16, '13-16'))),
                           'no_capture': bins([r['no_capture'] for r in selected], ((9, '0-9'), (39, '10-39'), (99, '40-99'), (199, '100-199'))),
                           'source_termination_games': Counter(by_id[g]['metadata']['termination'] for g in selected_ids),
                           'players': player_summary([by_id[g] for g in selected_ids]),
                           'den_now_rows': sum(r['den_now'] for r in selected),
                           'max_player_rows': max(Counter(p for r in selected for p in participants[r['source_game_id']]).values(), default=0),
                           'max_player_pair_rows': max(Counter(tuple(sorted(participants[r['source_game_id']])) for r in selected).values(), default=0),
                           'local_components': len({memberships[g] for g in selected_ids})},
               'teacher_calls': 0, 'training_updates': 0, 'roles_assigned': False,
               'limitations': ['Priority is an observable coverage heuristic, not a playing-strength rating.',
                               'Displayed BKR is a page snapshot, not certified historical strength.',
                               'Baseline source-contract hypothesis is retained; this is not production certification.',
                               'Local board-family grouping has not been joined with Mac historical/protected sets.',
                               'Counter buckets suppress preview repetition only; complete histories/counters remain intact.',
                               'Source results are metadata, never target value labels.'],
               'code_sha256': {str(p.relative_to(root)): sha256_file(p) for p in (
                   Path(__file__), root / 'src/jungle_nnue/data/brainking_collector.py',
                   root / 'src/jungle_nnue/data/standard_dataset.py', root / 'src/jungle_nnue/data/grouping.py')},
               'output': str(output.relative_to(root)),
               'output_files': {p.name: {'sha256': sha256_file(p), 'bytes': p.stat().st_size} for p in sorted(output.iterdir()) if p.is_file()},
               'elapsed_seconds': time.perf_counter() - start}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    run(root, args.data.resolve(), args.baseline.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
