"""Import labelled complete prefixes with sealed joint-graph protection."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
import sqlite3
import tempfile
import time
import zipfile

from .development import sha256_file
from .label_store import canonical_json, request_key
from .labeled_transfer import _binding, _json, _lines, _path, _simplex
from .research import row_family
from .supervision_study import committed_config, provenance
from ..engine.context import observation
from ..engine.game import position_hash
from ..engine.rules import Move, Position, adjudicate, initial_position, play
from ..engine.teacher import write_json

SCHEMA = 'jungle-brainking-label-import-v1'
SOURCE_SCHEMA = 'jungle-brainking-unassigned-label-v1'
HEX = re.compile('[0-9a-f]{64}')


def validate_record(row, teacher):
    """Check endpoint/teacher identities; longest-prefix replay is separate."""
    if row.get('schema') != SOURCE_SCHEMA or row.get('role') != 'unassigned':
        raise ValueError('BrainKing source must retain its unassigned role')
    proof, req = row['provenance'], row['request']
    if (proof.get('source') != 'brainking' or proof.get('sample_kind') != 'anchor'
            or proof.get('history_origin') != 'complete-natural-game'
            or not isinstance(proof.get('source_game_id'), str) or not proof['source_game_id'].isdigit()
            or not isinstance(row.get('local_component'), str) or not row['local_component']
            or row['teacher_spec'] != teacher or req.get('mode') != 'root'
            or type(req.get('visits')) is not int or req['visits'] != 64
            or set(req) != {'id', 'initial', 'moves', 'mode', 'visits'}
            or req['id'] != proof.get('candidate_id') or not isinstance(req['id'], str) or not req['id']):
        raise ValueError('BrainKing request, source or teacher identity differs')
    p = Position.from_dict(row['position'])
    if (p.rules.max_plies != 400 or p.rules.max_no_capture != 200
            or req['initial'] != initial_position().to_dict()
            or not isinstance(req['moves'], list) or len(req['moves']) != p.ply
            or p.ply <= 16 or adjudicate(p) is not None):
        raise ValueError('nonterminal standard natural-history contract differs')
    for move in req['moves']:
        if type(move) is not list or len(move) != 2:
            raise ValueError('invalid complete history move')
        Move(*move)
    _simplex(row['teacher_wld'])
    for value in (row['position_sha256'], row['request_key'], row['response_sha256'],
                  proof['family'], proof['raw_sha256']):
        if not isinstance(value, str) or not HEX.fullmatch(value):
            raise ValueError('invalid BrainKing SHA256 field')
    if (position_hash(p) != row['position_sha256'] or request_key(req, teacher) != row['request_key']
            or row_family(observation(p, check_terminal=False)) != proof['family']):
        raise ValueError('BrainKing position, request or family hash differs')
    return p


def joint_groups(game_families, aliases, hits, blocked_families):
    """Propagate protection across saved histories, source aliases and NPZ roots."""
    parent = {g: g for g in game_families}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    family_owner, alias_owner, npz_owner = {}, {}, {}
    direct = set()
    for game, families in game_families.items():
        alias = aliases[game]
        if alias in alias_owner:
            union(game, alias_owner[alias])
        else:
            alias_owner[alias] = game
        for family in families:
            if family in family_owner:
                union(game, family_owner[family])
            else:
                family_owner[family] = game
            hit = hits.get(family)
            if family in blocked_families or hit and (hit['family_protected'] or hit['game_protected']):
                direct.add(game)
            if hit and hit['canonical']:
                canonical = hit['canonical']
                if canonical in npz_owner:
                    union(game, npz_owner[canonical])
                else:
                    npz_owner[canonical] = game
    components = defaultdict(list)
    for game in parent:
        components[find(game)].append(game)
    assigned, protected = {}, set()
    for games in components.values():
        assigned.update({g: min(games) for g in games})
        if direct.intersection(games):
            protected.update(games)
    return assigned, protected, direct


def registry_index(root, cfg, families):
    """Use immutable indexed metadata; never scan/hash the large registry."""
    path = _path(root, cfg['path'])
    if Path(str(path) + '-wal').exists():
        raise ValueError('sealed registry has an active WAL')
    before = path.stat()
    connection = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        meta = {k: _json(v) for k, v in connection.execute(
            'SELECT key,value FROM meta WHERE key IN (?,?)', ('sealed', 'protection_sha256'))}
        seal = meta['sealed']
        if (seal['sha256'] != cfg['seal_sha256']
                or meta['protection_sha256'] != cfg['protection_sha256']
                or seal['protection_sha256'] != cfg['protection_sha256']
                or hashlib.sha256(canonical_json({k: v for k, v in seal.items() if k != 'sha256'}).encode()).hexdigest() != seal['sha256']):
            raise ValueError('sealed registry protection identity differs')
        public = {key.hex() for key, in connection.execute('SELECT key FROM public')}
        keys = sorted(set(families) - public)
        hits = {}
        for start in range(0, len(keys), 400):
            part = keys[start:start + 400]
            sql = ('SELECT f.key,f.protected,g.canonical,g.protected FROM families f '
                   'LEFT JOIN games g ON g.id=f.owner WHERE f.key IN (' + ','.join('?' for _ in part) + ')')
            for family, fp, canonical, gp in connection.execute(sql, [bytes.fromhex(k) for k in part]):
                hits[family.hex()] = {'family_protected': bool(fp),
                    'canonical': canonical.hex() if canonical is not None else None,
                    'game_protected': bool(gp) if gp is not None else False}
    finally:
        connection.close()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('sealed registry changed during read-only import')
    return hits, public


def import_labels(root, protocol):
    root = Path(root); path = root / protocol
    cfg = committed_config(root, path)
    if (cfg['schema'] != SCHEMA or cfg['public_prefix_plies'] != 16
            or type(cfg['expected_rows']) is not int or not 0 < cfg['expected_rows'] <= 50000):
        raise ValueError('unexpected BrainKing import protocol')
    target = _path(root, cfg['output'])
    if target.exists():
        raise ValueError('preserve previous BrainKing import')
    bindings = {k: _binding(root, v) for k, v in cfg['inputs'].items()}
    prior = _json(bindings['teacher_manifest'].read_bytes())
    teacher = _json(_binding(root, prior['teacher_spec']).read_bytes())
    if (not prior['ready_for_exploratory_training'] or teacher.get('backend') != 'cuda'
            or teacher != prior['remote_binding']['teacher_spec']):
        raise ValueError('prior verified CUDA label import required')
    old_families = {}
    for domain in ('natural', 'dev', 'c100000'):
        with bindings[domain].open('rb') as stream:
            old_families[domain] = {row_family(row) for _, row in _lines(stream)}
    old_exclusion = _json(bindings['opening_exclusion'].read_bytes())
    if (old_exclusion['schema'] != 'jungle-misty-scale-opening-exclusion-v1'
            or old_exclusion['public_prefix_plies'] != 8 or old_exclusion['confirmation_opened']):
        raise ValueError('prior opening protection identity differs')
    started = time.perf_counter(); deadline = started + cfg['seconds']
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.brainking-labels-', dir=target.parent) as temporary:
        stage = Path(temporary); raw_path = stage / 'unassigned.jsonl'
        longest, aliases, endpoints, counts = {}, {}, defaultdict(dict), Counter()
        ids, requests, positions = set(), set(), set()
        source_counts = {k: Counter() for k in ('selection', 'stratum', 'source_termination')}
        content = hashlib.sha256()
        with zipfile.ZipFile(bindings['zip']) as archive:
            infos = archive.infolist()
            if (len(infos) != 1 or infos[0].filename != 'labeled-50000.jsonl'
                    or infos[0].file_size != cfg['expanded_bytes'] or infos[0].flag_bits & 1):
                raise ValueError('unexpected BrainKing ZIP inventory')
            with archive.open(infos[0]) as stream, raw_path.open('wb') as output:
                for raw, row in _lines(stream):
                    if time.perf_counter() >= deadline:
                        raise TimeoutError('BrainKing import budget exceeded')
                    p = validate_record(row, teacher)
                    req = row['request']; game = row['provenance']['source_game_id']
                    if req['id'] in ids or row['request_key'] in requests or row['position_sha256'] in positions:
                        raise ValueError('duplicate BrainKing request or complete state')
                    ids.add(req['id']); requests.add(row['request_key']); positions.add(row['position_sha256'])
                    moves = tuple(map(tuple, req['moves'])); old = longest.get(game, ())
                    common = min(len(old), len(moves))
                    if old[:common] != moves[:common]:
                        raise ValueError('same source game has conflicting histories')
                    if len(moves) > len(old):
                        longest[game] = moves
                    if game in aliases and aliases[game] != row['local_component']:
                        raise ValueError('same game has conflicting source components')
                    aliases[game] = row['local_component']; endpoints[game][p.ply] = row['position_sha256']
                    counts[game] += 1
                    for key, counter in source_counts.items():
                        counter[row['provenance'][key]] += 1
                    output.write(raw); content.update(raw)
        if sum(counts.values()) != cfg['expected_rows'] or content.hexdigest() != cfg['jsonl_sha256']:
            raise ValueError('BrainKing row count or expanded hash differs')
        game_families, opening_families = {}, set(old_exclusion['families'])
        checked_moves = 0
        for game, moves in longest.items():
            p = initial_position(); families = set()
            for move in moves:
                if time.perf_counter() >= deadline:
                    raise TimeoutError('BrainKing prefix replay budget exceeded')
                p = play(p, Move(*move)); checked_moves += 1
                if p.ply in endpoints[game] and position_hash(p) != endpoints[game][p.ply]:
                    raise ValueError('BrainKing full prefix differs from labelled position')
                family = row_family(observation(p, check_terminal=False))
                if p.ply > 8:
                    opening_families.add(family)
                if p.ply > 16:
                    families.add(family)
            game_families[game] = families
        all_families = set().union(*game_families.values())
        hits, public = registry_index(root, cfg['registry'], all_families)
        game_families = {g: fs - public for g, fs in game_families.items()}
        assignments, protected, direct = joint_groups(game_families, aliases, hits,
            old_families['dev'] | set(old_exclusion['families']))
        train, quarantine = stage / 'brainking.jsonl', stage / 'quarantine.jsonl'
        retained = public_rows = 0; retained_games, retained_groups = set(), set()
        protocol_hash = sha256_file(path)
        with raw_path.open('rb') as stream, train.open('w') as tr, quarantine.open('w') as qu:
            for _, row in _lines(stream):
                game = row['provenance']['source_game_id']
                if game in protected or row['provenance']['family'] in public:
                    qu.write(canonical_json({'source_record': row, 'reason':
                        'protected-joint-source-component' if game in protected else 'public-family'}) + '\n')
                    public_rows += int(game not in protected)
                    continue
                p = Position.from_dict(row['position'])
                group = 'brainking-component:' + cfg['registry']['seal_sha256'] + ':' + assignments[game]
                result = {**observation(p), 'dataset_schema': 'jungle-standard-teacher-row-v1',
                    'id': row['request']['id'], 'episode_id': 'brainking:game:' + game,
                    'group_id': group, 'position': row['position'], 'position_sha256': row['position_sha256'],
                    'split': 'train', 'weight': 1., 'target_wld': row['teacher_wld'],
                    'request': row['request'], 'request_key': row['request_key'], 'teacher_spec': teacher,
                    'response_sha256': row['response_sha256'], 'sample_kind': 'anchor',
                    'provenance': {**row['provenance'], 'original_role': 'unassigned',
                        'source_local_component': row['local_component'],
                        'source_archive_sha256': cfg['inputs']['zip']['sha256'],
                        'import_protocol_sha256': protocol_hash}}
                tr.write(canonical_json(result) + '\n')
                retained += 1; retained_games.add(game); retained_groups.add(group)
        if not retained:
            raise ValueError('all BrainKing material is protected')
        def bound(file, **extras):
            return {'path': (target / file.name).relative_to(root).as_posix(),
                    'sha256': sha256_file(file), 'bytes': file.stat().st_size, **extras}
        exclusion = {**old_exclusion, 'families': sorted(opening_families),
            'base': cfg['inputs']['opening_exclusion'], 'source_archive': cfg['inputs']['zip'],
            'source_prefix_plies': 16, 'teacher_calls': 0, 'confirmation_opened': False,
            'scope': 'Prior protected families plus saved BrainKing histories after eight plies; no raw whole-game certification.'}
        write_json(stage / 'opening-exclusion.json', exclusion)
        audit = {'schema': SCHEMA, 'passed': True, 'ready_for_exploratory_training': True,
            'input_rows': cfg['expected_rows'], 'retained_rows': retained,
            'source_games': len(longest), 'retained_source_games': len(retained_games),
            'retained_components': len(retained_groups), 'quarantined_rows': cfg['expected_rows'] - retained,
            'protected_game_ids': sorted(protected), 'direct_protected_game_ids': sorted(direct),
            'public_family_rows_excluded': public_rows, 'all_prefix_moves_replayed': checked_moves,
            'nonpublic_history_families': len(all_families), 'registry_matched_families': len(hits),
            'registry_hits': hits, 'seal_sha256': cfg['registry']['seal_sha256'],
            'protection_sha256': cfg['registry']['protection_sha256'], 'registry_hash_recomputed': False,
            'source_sampling_counts': {k: dict(c) for k, c in source_counts.items()},
            'overlap_family_counts': {k: len(all_families & fs) for k, fs in old_families.items()},
            'raw_teacher_responses_available': False, 'whole_source_games_available': False,
            'teacher_calls': 0, 'confirmation_opened': False, 'elapsed_seconds': time.perf_counter() - started}
        write_json(stage / 'audit.json', audit)
        manifest = {'schema': SCHEMA, 'record_date': cfg['record_date'], **provenance(root, path),
            'inputs': cfg['inputs'], 'registry': cfg['registry'], 'teacher_spec': teacher,
            'ready_for_exploratory_training': True, 'splits': {'brainking': bound(train, rows=retained)},
            'opening_exclusion': bound(stage / 'opening-exclusion.json'),
            'audit': bound(stage / 'audit.json'), 'quarantine': bound(quarantine),
            'unassigned_source': bound(raw_path, rows=cfg['expected_rows']),
            'scope': 'Complete saved source prefixes and declared CUDA labels; missing whole-game tails/HTML/native responses remain unverified.'}
        write_json(stage / 'manifest.json', manifest)
        if sum(p.stat().st_size for p in stage.iterdir()) > cfg['artifact_bytes']:
            raise ValueError('BrainKing import storage budget exceeded')
        if target.exists():
            raise ValueError('BrainKing import target appeared during staging')
        stage.rename(target)
    return audit
