"""Selected-seed coverage and verifier receipt hazards in scale matches."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.misty_match_experiment import scale_players, load_scale_models, long_players
from jungle_nnue.engine.search_experiment import line_audit
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import Position
from jungle_nnue.capacity_restart_matches import WideF1Evaluator
from jungle_nnue.inference import CPUModel
from test_capacity_restart_matches import document, BINDING


def training():
    trials = []; historical = []
    for seed in (1729, 1730, 1731):
        for condition in ('C10-L', 'C100-L', 'R10'):
            name = 'F1-H512-' + condition
            selected = {'condition': name, 'binding': {'condition': name, 'seed': seed, 'step': 384},
                        'path': f'{name}-{seed}.json', 'sha256': 'a' * 64, 'selected_sha256': 'b' * 64}
            base = {'architecture': 'F1-H512', 'spec': {'kind': 'f1', 'hidden': 512}, 'seed': seed}
            if condition == 'R10':
                historical.append({**base, **selected})
            else:
                trials.append({**base, 'selections': {'L': selected}})
    return {'schema': 'jungle-large-data-training-result-v1', 'trials': trials, 'historical': historical}


class MistyScaleTests(unittest.TestCase):
    def test_long_selection_requires_both_pools_and_every_seed(self):
        result = training()
        for trial in result['trials']:
            trial['architecture'] = 'PT-H128'
            item = trial['selections']['L']
            item['condition'] = item['condition'].replace('F1-H512', 'PT-H128')
            item['binding']['condition'] = item['condition']
        self.assertEqual(len(long_players(result, 'PT-H128')), 6)
        for changes in ('missing', 'duplicate', 'wrong_seed'):
            changed = copy.deepcopy(result)
            if changes == 'missing': changed['trials'].pop()
            elif changes == 'duplicate': changed['trials'].append(changed['trials'][0])
            else: changed['trials'][0]['selections']['L']['binding']['seed'] = 1731
            with self.assertRaises(ValueError): long_players(changed, 'PT-H128')

    def test_missing_duplicate_or_mislabeled_seed_cannot_be_silently_selected(self):
        result = training(); players = scale_players(result)
        self.assertEqual(len(players), 9)
        missing = copy.deepcopy(result); missing['historical'].pop()
        duplicate = copy.deepcopy(result); duplicate['trials'].append(duplicate['trials'][0])
        wrong = copy.deepcopy(result); wrong['trials'][0]['selections']['L']['binding']['seed'] = 1731
        for changed in (missing, duplicate, wrong):
            with self.assertRaises(ValueError):
                scale_players(changed)

    def test_foreign_verification_receipt_is_rejected_before_models_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); result = training()
            (root / 'training.json').write_text(json.dumps(result))
            (root / 'checked.json').write_text(json.dumps({'passed': True, 'training_result_sha256': 'c' * 64}))
            cfg = {'players': scale_players(result)}
            for key, path in (('training_result', 'training.json'), ('training_verification', 'checked.json')):
                cfg[key] = {'path': path, 'sha256': sha256_file(root / path)}
            with self.assertRaisesRegex(ValueError, 'verified frozen selections'):
                load_scale_models(root, cfg)

    def test_probability_oracle_audits_optimized_search_value(self):
        data = document(64)
        fast = WideF1Evaluator(data, {'kind': 'f1', 'hidden': 64}, BINDING)
        board = [0] * 63; board[17], board[45] = 2, -3
        position = Position(tuple(board), side=1, ply=49, no_capture=13)
        result = search(position, fast, max_depth=2, max_nodes=250000, time_limit=10).to_dict()
        self.assertEqual(result['completed_depth'], 2)
        self.assertLess(line_audit(position.to_dict(), result, CPUModel(data)), 1e-12)


if __name__ == '__main__':
    unittest.main()
