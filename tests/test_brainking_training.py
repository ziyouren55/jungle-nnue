"""Check the handoff between unassigned labels and grouped train/dev data."""

import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.brainking_training import prepare
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.standard_dataset import family
from jungle_nnue.data.standard_training_inputs import load
from jungle_nnue.engine.game import Game, position_hash
from jungle_nnue.engine.rules import initial_position, legal_moves


class BrainKingTrainingTests(unittest.TestCase):
    def test_preserves_targets_and_keeps_whole_connected_components_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = initial_position()
            game = Game(initial)
            rows = []
            for i in range(3):
                position = game.push(legal_moves(game.position)[0])
                group = 'group-1' if i < 2 else 'group-2'
                rows.append({'schema': 'jungle-brainking-unassigned-label-v1', 'role': 'unassigned',
                             'teacher_spec': {'order': ['W', 'L', 'D']}, 'teacher_wld': [0.2, 0.3, 0.5],
                             'local_component': group, 'position': position.to_dict(),
                             'position_sha256': position_hash(position), 'request_key': f'request-{i}',
                             'request': {'id': f'candidate-{i}', 'mode': 'root', 'visits': 64},
                             'provenance': {'source': 'brainking', 'source_game_id': f'game-{i}',
                                            'candidate_id': f'candidate-{i}', 'family': family(position),
                                            'human_result_wld': [1, 0, 0], 'source_termination': 'timeout'}})
            source, receipt = root / 'source.jsonl', root / 'receipt.json'

            def publish():
                source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                receipt.write_text(json.dumps({'stop_reason': 'complete', 'last_error': None, 'completed': len(rows),
                    'target': len(rows), 'export': {'bytes': source.stat().st_size, 'sha256': sha256_file(source),
                                                   'rows': len(rows)}}))

            publish()
            manifest = prepare(source, receipt, root / 'prepared')
            prepared = load(root / 'prepared', manifest)
            by_id = {row['id']: row for split in prepared.values() for row in split}
            self.assertEqual(len(by_id), 3)
            self.assertEqual(by_id['candidate-0']['split'], by_id['candidate-1']['split'])
            self.assertNotEqual(by_id['candidate-0']['split'], by_id['candidate-2']['split'])
            self.assertEqual(by_id['candidate-0']['target_wld'], [0.2, 0.3, 0.5])
            self.assertEqual(by_id['candidate-0']['human_result_wld'], [1, 0, 0])

            rows[2]['provenance']['family'] = rows[0]['provenance']['family']
            publish()
            with self.assertRaisesRegex(ValueError, 'crosses components'):
                prepare(source, receipt, root / 'unsafe')
            self.assertFalse((root / 'unsafe').exists())
