"""Independent risks in source aliases, whole-component protection and labels."""
import copy
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

from jungle_nnue.data.brainking_labels import joint_groups, registry_index, validate_record
from jungle_nnue.data.label_store import canonical_json, request_key
from jungle_nnue.data.research import row_family
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.game import position_hash
from jungle_nnue.engine.rules import initial_position, legal_moves, play


class BrainKingLabelsTests(unittest.TestCase):
    def test_protection_spreads_through_alias_then_sealed_npz_root(self):
        families = {'a': {'fa'}, 'b': {'fb'}, 'c': {'fc'}, 'd': {'fd'}}
        aliases = {'a': 'shared', 'b': 'shared', 'c': 'third', 'd': 'fourth'}
        hits = {'fb': {'canonical': 'npz-root', 'family_protected': False, 'game_protected': False},
                'fc': {'canonical': 'npz-root', 'family_protected': False, 'game_protected': True}}
        groups, protected, direct = joint_groups(families, aliases, hits, set())
        self.assertEqual(protected, {'a', 'b', 'c'})
        self.assertEqual(direct, {'c'})
        self.assertEqual([groups[g] for g in ('a', 'b', 'c', 'd')], ['a', 'a', 'a', 'd'])
        groups2, protected2, _ = joint_groups(dict(reversed(list(families.items()))), aliases, hits, set())
        self.assertEqual((groups2, protected2), (groups, protected))

    def test_unassigned_source_alias_is_not_a_game_id_and_human_result_is_metadata(self):
        p = initial_position(); moves = []
        for _ in range(17):
            move = legal_moves(p)[0]; moves.append(move.to_list()); p = play(p, move)
        teacher = {'declared-teacher': 'fixed'}
        request = {'id': 'brainking:123:17', 'initial': initial_position().to_dict(),
                   'moves': moves, 'mode': 'root', 'visits': 64}
        row = {'schema': 'jungle-brainking-unassigned-label-v1', 'role': 'unassigned',
            'local_component': 'different-source-alias', 'position': p.to_dict(),
            'position_sha256': position_hash(p), 'request': request, 'request_key': request_key(request, teacher),
            'teacher_spec': teacher, 'teacher_wld': [.2, .3, .5], 'response_sha256': 'a' * 64,
            'provenance': {'source': 'brainking', 'sample_kind': 'anchor', 'history_origin': 'complete-natural-game',
                'source_game_id': '123', 'candidate_id': request['id'], 'raw_sha256': 'b' * 64,
                'family': row_family(observation(p)), 'human_result_wld': [1, 0, 0]}}
        self.assertEqual(validate_record(row, teacher), p)
        for key, value in [('role', 'confirmation'), ('teacher_wld', [float('nan'), .3, .5]),
                           ('request_key', 'c' * 64), ('position_sha256', 'd' * 64)]:
            changed = copy.deepcopy(row); changed[key] = value
            with self.assertRaises(ValueError):
                validate_record(changed, teacher)

    def test_registry_game_protection_is_read_even_when_family_flag_is_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root / 'registry.sqlite3'
            connection = sqlite3.connect(path)
            connection.executescript('CREATE TABLE meta(key TEXT,value TEXT); CREATE TABLE public(key BLOB);'
                'CREATE TABLE families(key BLOB,owner INTEGER,protected INTEGER);'
                'CREATE TABLE games(id INTEGER,canonical BLOB,protected INTEGER);')
            body = {'protection_sha256': 'p' * 64}
            seal = {**body, 'sha256': hashlib.sha256(canonical_json(body).encode()).hexdigest()}
            connection.executemany('INSERT INTO meta VALUES(?,?)',
                [('sealed', canonical_json(seal)), ('protection_sha256', canonical_json('p' * 64))])
            connection.execute('INSERT INTO families VALUES(?,?,?)', (bytes.fromhex('a' * 64), 7, 0))
            connection.execute('INSERT INTO games VALUES(?,?,?)', (7, bytes.fromhex('12' * 16), 1))
            connection.commit(); connection.close()
            cfg = {'path': path.name, 'seal_sha256': seal['sha256'], 'protection_sha256': 'p' * 64}
            hits, public = registry_index(root, cfg, {'a' * 64})
            self.assertFalse(hits['a' * 64]['family_protected'])
            self.assertTrue(hits['a' * 64]['game_protected'])
            self.assertEqual(public, set())
            bad = {**cfg, 'seal_sha256': 'wrong'}
            with self.assertRaises(ValueError):
                registry_index(root, bad, {'a' * 64})
