"""Bind local BrainKing train/dev and sealed CUDA NPZ labels for mixed training."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import tempfile

from .development import sha256_file
from .label_store import request_key
from .labeled_transfer import _lines, _row_state
from .research import row_family
from ..engine.context import observation
from ..engine.rules import Move, Position, play

DOMAIN_KEY = 'training_domain'
RESTART_FIELDS = ('id', 'episode_id', 'group_id', 'sample_kind', 'target_wld', 'request_key',
                  'position', 'board', 'common_globals', 'history', 'rules', 'schema',
                  'dataset_schema', 'split')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_file(root, item):
    name = item.get('path', item.get('file'))
    if Path(name).name != name:
        raise ValueError('Expected a local filename in the input manifest.')
    path = root / name
    if sha256_file(path) != item['sha256'] or ('bytes' in item and path.stat().st_size != item['bytes']):
        raise ValueError(f'Input file hash or size differs: {path}')
    return path


def write_row(stream, row):
    stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')


def brainking_families(prepared, expected_tasks):
    manifest = read(prepared / 'manifest.json')
    if (manifest['schema'] != 'jungle-brainking-materialized-v1'
            or manifest['input_sha256']['old_tasks'] != expected_tasks):
        raise ValueError('BrainKing history inventory references other inputs.')
    name = 'family-components.csv'
    path = checked_file(prepared, {'path': name, **manifest['files'][name]})
    with path.open(encoding='ascii', newline='') as stream:
        families = {}
        for row in csv.DictReader(stream):
            family, component = row['board_family'], row['local_component']
            if families.setdefault(family, component) != component:
                raise ValueError('BrainKing mirror family has inconsistent component membership.')
    return families


def scan_brainking(path, split, expected_count, families, stream=None):
    ids, groups, observed = set(), set(), set()
    with path.open('rb') as rows:
        for _, row in _lines(rows):
            family = row_family(row)
            if (row['split'] != split or row['id'] in ids or family != row['board_family']
                    or families.get(family) != row['group_id']):
                raise ValueError('BrainKing split, row or mirror-family identity differs.')
            ids.add(row['id'])
            groups.add(row['group_id'])
            observed.add(family)
            if stream is not None:
                write_row(stream, {**row, DOMAIN_KEY: 'brainking'})
    if len(ids) != expected_count:
        raise ValueError('BrainKing split count differs.')
    return ids, groups, observed


def collect_restart(exports, export, frozen, bk_families, bk_ids, spool):
    ids, ordinals, families, overlaps, blocked = set(), set(), set(), set(), set()
    for item in export['files']:
        path = checked_file(exports, item)
        count = 0
        with path.open('rb') as source:
            for _, row in _lines(source):
                position = _row_state(row, 'train', unit_weight=True)
                proof, request = row['provenance'], row['request']
                family = row_family(row)
                ordinal = row['transfer_ordinal']
                if (family != proof['family'] or row['id'] != proof['candidate_id']
                        or row['episode_id'] != proof['source_game_id']
                        or row['id'] in ids or row['id'] in bk_ids
                        or type(ordinal) is not int or ordinal in ordinals
                        or row['teacher_spec'] != frozen['teacher_spec']
                        or row['transfer_manifest_sha256'] != frozen['manifest_sha256']
                        or proof['seal_sha256'] != frozen['seal_sha256']
                        or proof['original_role'] != 'train' or row['sample_kind'] != 'restart-anchor'
                        or request['moves'] != [] or request['initial'] != position.to_dict()
                        or request['mode'] != 'root' or request['visits'] != 64
                        or row['request_key'] != request_key(request, row['teacher_spec'])):
                    raise ValueError('NPZ export request, position, role or teacher identity differs.')
                if family in bk_families:
                    overlaps.add(family)
                    blocked.add(row['group_id'])
                ids.add(row['id'])
                ordinals.add(ordinal)
                families.add(family)
                write_row(spool, {**{key: row[key] for key in RESTART_FIELDS},
                                  'board_family': family, DOMAIN_KEY: 'npz_restart'})
                count += 1
        if count != item['rows']:
            raise ValueError('NPZ export batch count differs.')
    expected = export['rows']
    if len(ids) != expected or ordinals not in (set(range(expected)), set(range(1, expected+1))):
        raise ValueError('NPZ export inventory is incomplete.')
    return families, overlaps, blocked


def add_opening_history(families, prepared):
    inventories = []
    seen = set()
    for root in prepared:
        filename = 'games.jsonl'
        item = read(root / 'manifest.json')['files'][filename]
        path = checked_file(root, {'path': filename, **item})
        inventories.append({'input': str(path), 'sha256': item['sha256']})
        with path.open('rb') as stream:
            for _, game in _lines(stream):
                gid = game['source_game_id']
                if gid in seen:
                    continue
                seen.add(gid)
                position = Position.from_dict(game['initial'])
                for recorded_move in game['moves'][:16]:
                    position = play(position, Move(*recorded_move))
                    if position.ply > 8:
                        families.add(row_family(observation(position, check_terminal=False)))
    return inventories, len(seen)


def item(path, rows):
    return {'path': path.name, 'rows': rows, 'bytes': path.stat().st_size, 'sha256': sha256_file(path)}


def prepare(brainking, transfer, prepared, output):
    if output.exists():
        raise ValueError('Use a new output directory.')
    bk = read(brainking / 'manifest.json')
    export_path = transfer / 'exports/manifest.json'
    export = read(export_path)
    frozen = export['binding']
    request_manifest = transfer / 'input/manifest.json'
    request_input = read(request_manifest)
    tasks = next(part for part in request_input['files'] if part['path'] == 'tasks.jsonl')
    if (bk['schema'] != 'jungle-standard-teacher-manifest-v1'
            or export['schema'] != 'jungle-labeled-transfer-export-v1' or export['complete'] is not True
            or export['rows'] != export['expected_rows'] or export['rows'] != frozen['rows']
            or export['rows'] != request_input['rows'] or bk['teacher_spec'] != frozen['teacher_spec']
            or sha256_file(request_manifest) != frozen['manifest_sha256'] or tasks['sha256'] != frozen['tasks_sha256']
            or request_input['seal_sha256'] != frozen['seal_sha256'] or request_input['role'] != 'train'):
        raise ValueError('Mixed source manifests or frozen teacher do not agree.')
    checked_file(transfer / 'input', tasks)
    families = brainking_families(prepared[-1], frozen['tasks_sha256'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.mixed-train-') as temporary:
        stage = Path(temporary) / 'dataset'
        stage.mkdir()
        train_path = stage / 'train.jsonl'
        dev_path = stage / 'dev.jsonl'
        bk_train, bk_dev = (checked_file(brainking, bk['splits'][split]) for split in ('train', 'dev'))
        dev_ids, dev_groups, dev_families = scan_brainking(bk_dev, 'dev', bk['splits']['dev']['rows'], families)
        with train_path.open('x', encoding='utf-8') as train:
            train_ids, train_groups, train_families = scan_brainking(
                bk_train, 'train', bk['splits']['train']['rows'], families, train)
            if train_ids & dev_ids or train_groups & dev_groups or train_families & dev_families:
                raise ValueError('BrainKing training and development split overlap.')
            with tempfile.TemporaryFile(mode='w+t', encoding='utf-8', dir=temporary) as spool:
                npz_families, overlaps, blocked = collect_restart(transfer / 'exports', export, frozen,
                                                                 families, train_ids | dev_ids, spool)
                counts = Counter()
                spool.seek(0)
                for line in spool:
                    row = json.loads(line)
                    if row['group_id'] in blocked:
                        counts['excluded'] += 1
                    else:
                        counts['usable'] += 1
                        train.write(line)
        if not counts['usable']:
            raise ValueError('No disjoint NPZ training rows remain.')
        shutil.copyfile(bk_dev, dev_path)
        dev = item(dev_path, len(dev_ids))
        if dev['sha256'] != bk['splits']['dev']['sha256']:
            raise ValueError('BrainKing development bytes changed.')
        exclusion = set(families) | npz_families
        history, games = add_opening_history(exclusion, prepared)
        exclusion_path = stage / 'opening-exclusions.json'
        exclusion_path.write_text(json.dumps({'public_prefix_plies': 8, 'history_inputs': history,
                                               'source_games': games, 'families': sorted(exclusion)}) + '\n',
                                  encoding='utf-8')
        manifest = {'schema': bk['schema'], 'dataset_id': 'brainking-npz-restart-mixed-v1',
                    'target_source': bk['target_source'], 'teacher_spec': bk['teacher_spec'],
                    'brainking_manifest_sha256': sha256_file(brainking / 'manifest.json'),
                    'npz_export_manifest_sha256': sha256_file(export_path),
                    'domains': {'brainking': len(train_ids), 'npz_restart': counts['usable']},
                    'npz_overlap_families': len(overlaps), 'npz_excluded_components': len(blocked),
                    'npz_excluded_rows': counts['excluded'],
                    'splits': {'train': item(train_path, len(train_ids) + counts['usable']), 'dev': dev},
                    'opening_exclusion': item(exclusion_path, len(exclusion))}
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        stage.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--brainking', type=Path, required=True)
    parser.add_argument('--transfer', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.brainking, args.transfer, args.prepared, args.output)
    print(json.dumps({key: result[key] for key in ('domains', 'npz_overlap_families', 'npz_excluded_rows', 'splits')}, indent=2))
