"""Materialize the frozen BrainKing preview as replayed, unlabeled teacher requests."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

from .brainking_audit import source_square
from .development import sha256_file
from .label_production import TASK_SCHEMA, immutable_jsonl, jsonl
from .standard_dataset import family
from ..engine.game import Game, position_hash
from ..engine.rules import Move, adjudicate, initial_position
from ..engine.verification import replay as independent_replay


def save_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def human_label(meta, side):
    winner = meta['source_winner_color']
    termination = meta['termination']
    if winner is None:
        if termination not in ('agreed_draw', 'finished_draw'):
            raise ValueError('source winner absent from a non-drawn game')
        return [0, 0, 1]
    if winner not in ('white', 'black') or termination in ('agreed_draw', 'finished_draw'):
        raise ValueError('source winner conflicts with source termination')
    return [1, 0, 0] if (winner == 'white') == (side == 1) else [0, 1, 0]


def prepare(root, audit, preview, source, old_tasks, output):
    start = time.perf_counter()
    if output.exists():
        raise FileExistsError(output)
    audit_summary = json.loads((audit / 'summary.json').read_text())
    preview_summary = json.loads((preview / 'comparison.json').read_text())
    files = {'games': audit / 'games.jsonl', 'observations': audit / 'observations.jsonl',
             'index': preview / 'preview-50000.csv', 'source': source / 'candidate_games.jsonl',
             'old_tasks': old_tasks}
    hashes = {name: sha256_file(path) for name, path in files.items()}
    old_manifest = json.loads(old_tasks.with_name('manifest.json').read_text())
    old_files = {item['path']: item for item in old_manifest['files']}
    expected = {
        'games': audit_summary['output_files']['games.jsonl']['sha256'],
        'observations': audit_summary['output_files']['observations.jsonl']['sha256'],
        'index': preview_summary['mixed_index_sha256'],
        'source': audit_summary['candidate_sha256'],
        'old_tasks': old_files[old_tasks.name]['sha256'],
    }
    if hashes != expected:
        raise ValueError('prepared input differs from its audit or transfer manifest')
    audited_games = {r['source_game_id']: r for r in jsonl(files['games'])}
    selected = defaultdict(dict)
    state_keys = set()
    with files['index'].open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            gid, ply = row['source_game_id'], int(row['ply'])
            game = audited_games[gid]
            if (row['role'] != 'unassigned' or ply <= 16 or ply in selected[gid] or
                    row['position_sha256'] in state_keys or row['local_component'] != game['local_component'] or
                    game['tier'] not in ('priority', 'regular', 'quiet_reserve')):
                raise ValueError('invalid candidate, role, or duplicate in frozen preview')
            selected[gid][ply] = row
            state_keys.add(row['position_sha256'])
    if len(state_keys) != 50000 or len(selected) != preview_summary['mixed_50000']['games']:
        raise ValueError('unexpected frozen preview inventory')
    family_groups = {}
    for row in jsonl(files['observations']):
        group = audited_games[row['source_game_id']]['local_component']
        if group is None or family_groups.setdefault(row['board_family'], group) != group:
            raise ValueError('a board family crosses local components')
    if len(family_groups) != audit_summary['unique_board_families']:
        raise ValueError('local board graph incomplete')
    old_families = {row['provenance']['family'] for row in jsonl(old_tasks)}
    if len(old_families) == 0:
        raise ValueError('missing WSL reference batch')
    old_matches = old_families & family_groups.keys()
    old_groups = {family_groups[key] for key in old_matches}
    starts = initial_position().to_dict()
    independent_cases = {}
    counts = Counter()
    terminations, labels, phases = Counter(), Counter(), Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.brainking-') as temp:
        stage = Path(temp) / 'pack'
        stage.mkdir()
        requests_path = stage / 'candidates.jsonl'
        games_path = stage / 'games.jsonl'
        with requests_path.open('x', encoding='utf-8') as req_stream, games_path.open('x', encoding='utf-8') as game_stream:
            for entry in jsonl(files['source']):
                gid = entry['source_game_id']
                if gid not in selected:
                    continue
                source_game = audited_games[gid]
                meta = source_game['metadata']
                raw = (source / entry['raw_path']).resolve()
                if (not raw.is_relative_to(source) or sha256_file(raw) != entry['raw_sha256'] or
                        entry['raw_sha256'] != source_game['raw_sha256'] or meta['source_game_id'] != gid):
                    raise ValueError('raw HTML provenance differs for game ' + gid)
                game = Game(initial_position())
                for text in entry['moves']:
                    game.push(Move(source_square(text[:2]), source_square(text[2:])))
                outcome = adjudicate(game.position)
                outcome_record = None if outcome is None else outcome.to_dict()
                if len(game.moves) != source_game['plies'] or outcome_record != source_game['target_outcome']:
                    raise ValueError('full replay differs from audit for game ' + gid)
                moves = [move.to_list() for move in game.moves]
                counts['games'] += 1
                game_group = source_game['local_component']
                write_row(game_stream, {'source_game_id': gid, 'initial': starts, 'moves': moves,
                                       'source_moves': entry['moves'], 'source_url': entry['source_url'],
                                       'raw_sha256': entry['raw_sha256'], 'metadata': meta,
                                       'target_outcome': outcome_record, 'local_component': game_group})
                winner_side = {'white': 1, 'black': -1, None: 0}[meta['source_winner_color']]
                matches_rules = outcome is not None and outcome.winner == winner_side
                for ply, row in sorted(selected[gid].items()):
                    pos = game.positions[ply]
                    state_hash = position_hash(pos)
                    board_family = family(pos)
                    if (state_hash != row['position_sha256'] or board_family != row['board_family'] or
                            family_groups[board_family] != game_group or adjudicate(pos) is not None or
                            pos.no_capture != int(row['no_capture'])):
                        raise ValueError('candidate state differs from frozen preview: ' + gid)
                    candidate_id = f'brainking:{gid}:{ply}'
                    request = {'id': candidate_id, 'initial': starts, 'moves': moves[:ply], 'mode': 'root', 'visits': 64}
                    hard = human_label(meta, pos.side)
                    item = {
                        'schema': 'jungle-brainking-unassigned-request-v1', 'role': 'unassigned',
                        'local_component': game_group, 'request': request, 'position': pos.to_dict(),
                        'position_sha256': state_hash, 'teacher_wld': None,
                        'provenance': {'source': 'brainking', 'source_game_id': gid, 'candidate_id': candidate_id,
                                       'raw_sha256': entry['raw_sha256'], 'family': board_family,
                                       'history_origin': 'complete-natural-game', 'sample_kind': 'anchor',
                                       'stratum': row['stratum'], 'selection': row['selection'],
                                       'source_termination': meta['termination'], 'source_winner_color': meta['source_winner_color'],
                                       'human_result_wld': hard, 'human_winner_matches_rule_terminal': matches_rules},
                    }
                    write_row(req_stream, item)
                    counts['positions'] += 1
                    counts['matching_rule_terminal_winner_rows'] += matches_rules
                    counts['old_wsl_exact_family_overlap_rows'] += board_family in old_matches
                    counts['rows_in_old_wsl_overlap_components'] += game_group in old_groups
                    labels[('win', 'loss', 'draw')[hard.index(1)]] += 1
                    terminations[meta['termination']] += 1
                    phases[row['selection']] += 1
                    key = row['stratum'], meta['termination'], row['selection']
                    prior = independent_cases.get(key)
                    if prior is None or ply > prior[1]:
                        independent_cases[key] = gid, ply, item, game
        if counts['positions'] != len(state_keys) or counts['games'] != len(selected):
            raise ValueError('source archive did not restore the full candidate inventory')

        gate = sorted({item[2]['request']['id']: item for item in independent_cases.values()}.values(),
                      key=lambda item: (int(item[0]), item[1]))
        gate_path = stage / 'native-inspect-requests.jsonl'
        independent_states = {}
        with gate_path.open('x', encoding='utf-8') as stream:
            for gid, ply, item, game in gate:
                if gid not in independent_states:
                    independent_states[gid] = independent_replay(game.to_dict())
                if independent_states[gid][ply] != item['position']:
                    raise ValueError('independent replay disagrees on a gate position')
                write_row(stream, item['request'])
        table = stage / 'family-components.csv'
        with table.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('board_family', 'local_component'))
            writer.writerows(sorted(family_groups.items()))
        handoff = {'schema': 'jungle-brainking-registry-query-v1', 'candidate_index_sha256': hashes['index'],
                   'family_table_sha256': sha256_file(table), 'family_count': len(family_groups),
                   'local_component_count': len(set(family_groups.values())),
                   'expected_registry_seal_sha256': old_manifest['seal_sha256'],
                   'scope': 'All post-16 eligible local game families, including unselected positions.'}
        save_json(stage / 'query.json', handoff)
        with ZipFile(stage / 'mac-history-check.zip', 'x', ZIP_DEFLATED, compresslevel=6) as bundle:
            for name in ('query.json', 'family-components.csv'):
                bundle.write(stage / name, name)
            bundle.write(root / 'scripts/check_brainking_registry.py', 'check_brainking_registry.py')
            bundle.writestr('README.txt', 'BrainKing 50,000 candidate history check\n'
                            'Extract the ZIP and run this command from the extracted directory on the Mac:\n\n'
                            '  python3 check_brainking_registry.py --registry /path/to/registry.sqlite3 '
                            '--output receipt.json\n\n'
                            'The script opens the sealed registry read-only. Return receipt.json to WSL.\n')
        manifest = {
            'schema': 'jungle-brainking-materialized-v1', 'input_sha256': hashes, 'counts': dict(counts),
            'code_sha256': {name: sha256_file(root / name) for name in (
                'src/jungle_nnue/data/brainking_prepare.py', 'scripts/check_brainking_registry.py',
                'src/jungle_nnue/engine/rules.py', 'src/jungle_nnue/engine/verification.py')},
            'human_result_by_side_to_move': labels, 'source_termination_rows': terminations,
            'selection_rows': phases, 'old_wsl_reference_board_families': len(old_families),
            'old_wsl_shared_board_families_all_observations': len(old_matches),
            'old_wsl_overlap_local_components': len(old_groups), 'mac_registry_checked': False,
            'independent_games': len(independent_states), 'native_inspect_requests': len(gate),
            'files': {p.name: {'sha256': sha256_file(p), 'bytes': p.stat().st_size} for p in sorted(stage.iterdir())},
            'elapsed_seconds': time.perf_counter() - start,
        }
        save_json(stage / 'manifest.json', manifest)
        stage.rename(output)
    return manifest


def registry_groups(family_groups, receipt):
    """Join local components through any shared old non-public component."""
    all_groups = set(family_groups.values())
    parents = {group: group for group in all_groups}
    old_owners = {}
    seen = set()
    direct_blocked = set()
    public = set()
    counts = Counter()

    def find(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    for row in receipt['matches']:
        board, group = row['family'], row['local_component']
        kind, old = row['kind'], row['old_component']
        if (board in seen or family_groups.get(board) != group or kind not in ('public', 'protected', 'unprotected') or
                (kind == 'unprotected' and old is None) or (kind == 'public' and old is not None)):
            raise ValueError('unexpected family match in receipt')
        seen.add(board)
        counts[kind] += 1
        if kind == 'public':
            public.add(board)
        elif kind == 'protected':
            direct_blocked.add(group)
        if old is not None:
            first, second = find(old_owners.setdefault(old, group)), find(group)
            smaller, larger = sorted((first, second), key=int)
            parents[larger] = smaller
    counts['no_match'] = len(family_groups) - len(seen)
    declared = Counter(receipt['counts'])
    if (any(type(v) is not int or v < 0 for v in declared.values()) or counts != declared or
            sorted(direct_blocked, key=int) != receipt['directly_blocked_local_components']):
        raise ValueError('registry receipt totals or protection declarations differ')
    groups = {group: find(group) for group in all_groups}
    return groups, {groups[group] for group in direct_blocked}, public


def freeze_tasks(folder, receipt_path, output):
    manifest = json.loads((folder / 'manifest.json').read_text())
    names = ('query.json', 'family-components.csv', 'candidates.jsonl')
    hashes = {name: sha256_file(folder / name) for name in names}
    if (manifest['schema'] != 'jungle-brainking-materialized-v1' or
            any(digest != manifest['files'][name]['sha256'] for name, digest in hashes.items())):
        raise ValueError('materialized pack files differ from their manifest')
    query = json.loads((folder / 'query.json').read_text())
    receipt = json.loads(receipt_path.read_text())
    if (receipt['schema'] != 'jungle-brainking-registry-receipt-v1' or
            receipt['query_sha256'] != hashes['query.json'] or
            receipt['registry_seal_sha256'] != query['expected_registry_seal_sha256'] or
            receipt['candidate_index_sha256'] != query['candidate_index_sha256'] or
            receipt['family_table_sha256'] != hashes['family-components.csv']):
        raise ValueError('registry receipt belongs to a different query, seal, or candidate index')
    with (folder / 'family-components.csv').open(encoding='ascii', newline='') as stream:
        family_groups = {row['board_family']: row['local_component'] for row in csv.DictReader(stream)}
    groups, blocked, public = registry_groups(family_groups, receipt)
    receipt_hash = sha256_file(receipt_path)
    counts = Counter()

    def tasks():
        for row in jsonl(folder / 'candidates.jsonl'):
            proof = row['provenance']
            local = row['local_component']
            if row['role'] != 'unassigned' or family_groups[proof['family']] != local:
                raise ValueError('materialized candidate has invalid role or family group')
            group = groups[local]
            if group in blocked:
                counts['protected_component'] += 1
                continue
            if proof['family'] in public:
                counts['public_family'] += 1
                continue
            counts['train'] += 1
            yield {'schema': TASK_SCHEMA, 'role': 'train',
                   'group_id': f'brainking:{receipt_hash}:{group}',
                   'request': row['request'], 'position': row['position'], 'position_sha256': row['position_sha256'],
                   'provenance': {**proof, 'original_role': 'train', 'local_component': local,
                                  'registry_receipt_sha256': receipt_hash,
                                  'registry_seal_sha256': receipt['registry_seal_sha256']}}
        if sum(counts.values()) != manifest['counts']['positions']:
            raise ValueError('receipt conversion did not account for all materialized rows')
        if not counts['train']:
            raise ValueError('no eligible tasks remain after the registry check')

    published = immutable_jsonl(output, tasks())
    return {'receipt_sha256': receipt_hash, 'rows_by_disposition': counts, 'tasks': published}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('audit', 'preview', 'source', 'old-tasks', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    result = prepare(root, *(p.resolve() for p in (args.audit, args.preview, args.source, args.old_tasks, args.output)))
    print(json.dumps(result, ensure_ascii=False, indent=2))
