"""Check human-label perspective, archived protection and the queue boundary."""

import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from jungle_nnue.data.brainking_prepare import freeze_tasks, human_label, registry_groups
from jungle_nnue.data.label_production import checked_task
from jungle_nnue.engine.game import position_hash
from jungle_nnue.engine.rules import initial_position
from scripts.check_brainking_registry import canonical_digest, check


class BrainKingPrepareTests(unittest.TestCase):
    def test_human_result_flips_with_side_and_retains_draw(self):
        for color, side in [('white', 1), ('black', -1)]:
            source = {'termination': 'timeout', 'source_winner_color': color}
            self.assertEqual(human_label(source, side), [1, 0, 0])
            self.assertEqual(human_label(source, -side), [0, 1, 0])
        self.assertEqual(human_label({'termination': 'agreed_draw', 'source_winner_color': None}, -1), [0, 0, 1])
        with self.assertRaises(ValueError):
            human_label({'termination': 'timeout', 'source_winner_color': None}, 1)

    def test_sealed_lookup_propagates_protection_and_publishes_only_clear_tasks(self):
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        def save(path, data):
            path.write_text(json.dumps(data) + '\n', encoding='utf-8')

        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            registry = folder / 'registry.sqlite3'
            table = folder / 'family-components.csv'
            keys = [str(i) * 64 for i in range(1, 6)]
            components = ['1', '1', '2', '3', '4']
            with table.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('board_family', 'local_component'))
                writer.writerows(zip(keys, components))
            seal = {'schema': 'jungle-npz-recovery-seal-v1', 'record': '已封存'}
            seal['sha256'] = canonical_digest(seal)
            with sqlite3.connect(registry) as db:
                db.executescript('CREATE TABLE meta(key PRIMARY KEY,value); CREATE TABLE public(key PRIMARY KEY);'
                                 'CREATE TABLE games(id PRIMARY KEY,canonical,protected);'
                                 'CREATE TABLE families(key PRIMARY KEY,owner,protected);')
                db.execute('INSERT INTO meta VALUES(?,?)', ('sealed', json.dumps(seal)))
                db.execute('INSERT INTO games VALUES(1,?,0)', (b'a' * 16,))
                db.executemany('INSERT INTO families VALUES(?,?,?)', [
                    (bytes.fromhex(keys[0]), None, 1), (bytes.fromhex(keys[1]), 1, 0),
                    (bytes.fromhex(keys[2]), 1, 0),
                ])
                db.execute('INSERT INTO public VALUES(?)', (bytes.fromhex(keys[3]),))
            query = {'schema': 'jungle-brainking-registry-query-v1', 'family_table_sha256': sha(table),
                     'expected_registry_seal_sha256': seal['sha256'], 'candidate_index_sha256': '2' * 64,
                     'family_count': 5, 'local_component_count': 4}
            save(folder / 'query.json', query)
            original_registry = sha(registry)
            receipt = check(folder, registry)
            self.assertEqual(sha(registry), original_registry)
            self.assertEqual(receipt['counts'], {'protected': 1, 'unprotected': 2, 'public': 1, 'no_match': 1})
            self.assertEqual(registry_groups(dict(zip(keys, components)), receipt),
                             ({'1': '1', '2': '1', '3': '3', '4': '4'}, {'1'}, {keys[3]}))
            receipt_path = folder / 'receipt.json'
            save(receipt_path, receipt)
            pos = initial_position()
            source = folder / 'candidates.jsonl'
            with source.open('w', encoding='utf-8') as stream:
                for key, group in zip(keys, components):
                    stream.write(json.dumps({'role': 'unassigned', 'local_component': group,
                         'request': {'id': 'brainking:' + key[0], 'initial': pos.to_dict(), 'moves': [], 'mode': 'root', 'visits': 64},
                         'position': pos.to_dict(), 'position_sha256': position_hash(pos),
                         'provenance': {'family': key, 'source': 'brainking', 'source_game_id': key[0], 'candidate_id': key}}) + '\n')
            manifest = {'schema': 'jungle-brainking-materialized-v1', 'counts': {'positions': 5},
                        'files': {name: {'sha256': sha(folder / name)}
                                  for name in ('query.json', 'family-components.csv', 'candidates.jsonl')}}
            save(folder / 'manifest.json', manifest)
            output = folder / 'train.jsonl'
            run = freeze_tasks(folder, receipt_path, output)
            self.assertEqual(run['rows_by_disposition'], {'protected_component': 3, 'public_family': 1, 'train': 1})
            task = json.loads(output.read_text())
            self.assertEqual(task['provenance']['family'], keys[4])
            self.assertEqual(checked_task(task), pos)
            receipt['query_sha256'] = '9' * 64
            save(receipt_path, receipt)
            with self.assertRaisesRegex(ValueError, 'different query'):
                freeze_tasks(folder, receipt_path, folder / 'bad.jsonl')
            self.assertFalse((folder / 'bad.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
