"""Exercise interruption, pilot gating and independent result export without a GPU."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data import brainking_label_production as labels
from jungle_nnue.engine.game import Game, position_hash
from jungle_nnue.engine.rules import initial_position, legal_moves


class BrainKingLabelsTests(unittest.TestCase):
    def test_resume_preserves_committed_labels_and_keeps_data_role_unassigned(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack = root / 'pack'
            pack.mkdir()
            folder = root / 'results'
            initial = initial_position()
            game = Game(initial)
            candidates = []
            for ordinal in range(3):
                game.push(legal_moves(game.position)[0])
                candidate_id = f'brainking:test:{ordinal}'
                candidates.append({
                    'schema': 'jungle-brainking-unassigned-request-v1', 'role': 'unassigned',
                    'position': game.position.to_dict(), 'position_sha256': position_hash(game.position),
                    'request': {'id': candidate_id, 'initial': initial.to_dict(),
                                'moves': [m.to_list() for m in game.moves], 'mode': 'root', 'visits': 64},
                    'teacher_wld': None, 'provenance': {'source': 'brainking', 'source_game_id': 'test',
                                                       'candidate_id': candidate_id, 'human_result_wld': [0, 1, 0]},
                })
            (pack / 'candidates.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in candidates))
            binding = {'native_inspection_ids': [candidates[2]['request']['id']], 'teacher_spec': {'backend': 'test'}}
            expected = {row['request']['id']: row['position_sha256'] for row in candidates}
            calls = []
            interrupt = True

            class Teacher:
                def __init__(self, root, cfg, path, deadline):
                    path.mkdir(parents=True)
                    self.responses = (path / 'responses.jsonl').open('w', encoding='utf-8')

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.responses.close()

                def ask(self, request):
                    nonlocal interrupt
                    if interrupt and len(calls) == 1:
                        interrupt = False
                        raise KeyboardInterrupt
                    calls.append(request['id'])
                    self.responses.write(json.dumps({'id': request['id']}) + '\n')
                    self.responses.flush()

            def audit(request, raw):
                self.assertEqual(json.loads(raw)['id'], request['id'])
                return [0.6, 0.1, 0.3], {'native': {'position_sha256': expected[request['id']]},
                                          'response_sha256': hashlib.sha256(raw.encode()).hexdigest()}

            with patch.multiple(labels, PACK='pack', PILOT=2, TOTAL=3, DISK_RESERVE=0,
                                device_probe=lambda: None, TeacherSession=Teacher, audit_saved=audit):
                first = labels.score(root, {}, binding, folder, 'pilot', 60)
                self.assertEqual((first['completed'], first['stop_reason']), (1, 'interrupted'))
                with self.assertRaisesRegex(ValueError, 'audited pilot'):
                    labels.score(root, {}, binding, folder, 'run', 60)
                self.assertEqual(labels.score(root, {}, binding, folder, 'pilot', 60)['completed'], 2)
                self.assertEqual(labels.score(root, {}, binding, folder, 'run', 60)['completed'], 3)
                self.assertEqual(labels.score(root, {}, binding, folder, 'run', 60)['completed'], 3)

            self.assertEqual(calls, ['brainking:test:2', 'brainking:test:0', 'brainking:test:1'])
            export = list(labels.jsonl(folder / 'labeled-50000.jsonl'))
            self.assertEqual(len(export), 3)
            for row in export:
                self.assertEqual(row['role'], 'unassigned')
                self.assertEqual(row['teacher_wld'], [0.6, 0.1, 0.3])
                self.assertEqual(row['provenance']['human_result_wld'], [0, 1, 0])
