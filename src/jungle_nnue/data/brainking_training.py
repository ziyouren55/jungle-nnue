"""Bind a completed BrainKing export and split whole connected game components."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from .development import sha256_file
from .katago_v201 import board_family
from .label_production import jsonl
from ..engine.context import observation
from ..engine.game import position_hash
from ..engine.rules import Position


def valid_wld(values):
    return (isinstance(values, list) and len(values) == 3 and
            all(type(v) in (float, int) and 0 <= v <= 1 for v in values) and abs(sum(values) - 1) <= 1e-6)


def development_groups(counts, percent, seed):
    order = sorted(counts, key=lambda group: hashlib.sha256(f'{seed}:{group}'.encode()).digest())
    if len(order) < 2:
        raise ValueError('Need at least two independent components to split.')
    target = max(1, round(sum(counts.values()) * percent / 100))
    chosen = set()
    count = 0
    for group in order[:-1]:
        chosen.add(group)
        count += counts[group]
        if count >= target:
            break
    return chosen


def prepare(source, receipt_path, output, *, dev_percent=10, seed=1729):
    if output.exists() or not 1 <= dev_percent <= 50:
        raise ValueError('Use a new output directory and a held-out percentage in 1..50.')
    receipt = json.loads(receipt_path.read_text())
    export = receipt['export']
    if (receipt['stop_reason'] != 'complete' or receipt['last_error'] is not None or
            receipt['completed'] != export['rows'] or receipt['target'] != export['rows'] or
            source.stat().st_size != export['bytes'] or sha256_file(source) != export['sha256']):
        raise ValueError('Input is not the completed BrainKing export recorded by the receipt.')

    ids, positions, families, games = set(), set(), {}, {}
    group_counts = Counter()
    teacher = None
    for row in jsonl(source):
        proof = row['provenance']
        gid, cid, family = proof['source_game_id'], proof['candidate_id'], proof['family']
        group = row['local_component']
        if teacher is None:
            teacher = row['teacher_spec']
        if (row['schema'] != 'jungle-brainking-unassigned-label-v1' or row['role'] != 'unassigned' or
                proof['source'] != 'brainking' or not group or cid in ids or row['position_sha256'] in positions or
                cid != row['request']['id'] or row['request']['mode'] != 'root' or row['request']['visits'] != 64 or
                row['teacher_spec'] != teacher or teacher['order'] != ['W', 'L', 'D'] or
                not valid_wld(row['teacher_wld']) or not valid_wld(proof['human_result_wld'])):
            raise ValueError('Inconsistent candidate, teacher or W/L/D target: ' + cid)
        if games.setdefault(gid, group) != group or families.setdefault(family, group) != group:
            raise ValueError('Source game or board family crosses components: ' + cid)
        ids.add(cid)
        positions.add(row['position_sha256'])
        group_counts[group] += 1
    if len(ids) != export['rows']:
        raise ValueError('Export inventory differs from the receipt.')

    dev = development_groups(group_counts, dev_percent, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.brainking-training-') as temp:
        stage = Path(temp) / 'dataset'
        stage.mkdir()
        counts = Counter()
        with (stage / 'train.jsonl').open('x', encoding='utf-8') as train, (stage / 'dev.jsonl').open('x', encoding='utf-8') as heldout:
            files = {'train': train, 'dev': heldout}
            for row in jsonl(source):
                proof = row['provenance']
                pos = Position.from_dict(row['position'])
                obs = observation(pos)
                if (position_hash(pos) != row['position_sha256'] or
                        board_family(obs['board'], 0, 'draw', 'none') != proof['family']):
                    raise ValueError('Observation does not restore the exported position and family.')
                split = 'dev' if row['local_component'] in dev else 'train'
                item = {**obs, 'dataset_schema': 'jungle-standard-teacher-row-v1',
                        'id': proof['candidate_id'], 'episode_id': proof['source_game_id'],
                        'group_id': row['local_component'], 'position': row['position'], 'split': split,
                        'sample_kind': 'anchor', 'target_wld': row['teacher_wld'],
                        'human_result_wld': proof['human_result_wld'], 'source_termination': proof['source_termination'],
                        'board_family': proof['family'], 'request_key': row['request_key']}
                files[split].write(json.dumps(item, separators=(',', ':'), allow_nan=False) + '\n')
                counts[split] += 1
        if sha256_file(source) != export['sha256'] or sum(counts.values()) != len(ids) or not all(counts.values()):
            raise ValueError('Export changed during preparation or a split is empty.')
        splits = {}
        for name in ('train', 'dev'):
            path = stage / (name + '.jsonl')
            splits[name] = {'path': path.name, 'rows': counts[name], 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
        manifest = {'schema': 'jungle-standard-teacher-manifest-v1', 'dataset_id': 'brainking-standalone-v1',
                    'source_sha256': export['sha256'], 'receipt_sha256': sha256_file(receipt_path),
                    'target_source': 'teacher_wld', 'teacher_spec': teacher, 'splits': splits,
                    'dev_percent_target': dev_percent, 'split_seed': seed, 'source_games': len(games),
                    'components': {'train': len(group_counts) - len(dev), 'dev': len(dev)},
                    'scope': 'Standalone BrainKing train/dev; no prior evaluation set or confirmation accessed.'}
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        stage.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dev-percent', type=int, default=10)
    parser.add_argument('--seed', type=int, default=1729)
    args = parser.parse_args()
    result = prepare(args.source, args.receipt, args.output, dev_percent=args.dev_percent, seed=args.seed)
    print(json.dumps({k: result[k] for k in ('source_games', 'components', 'splits')}, ensure_ascii=False, indent=2))
