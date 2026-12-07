"""Width-study identity and real large-front numerical compatibility."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from jungle_nnue.engine.context import observation
from jungle_nnue.engine.rules import Position
from jungle_nnue.pikafish_transfer.relation_model import RelationNetwork, batch
from jungle_nnue.relation_study import config, layout, probabilities

ROOT = Path(__file__).resolve().parents[1]


class RelationWidthTrainingTests(unittest.TestCase):
    def test_width_protocol_rejects_silent_representation_or_budget_changes(self):
        original = json.loads((ROOT / 'configs/experiments/pt-relation-width-v1.json').read_text())
        with patch('jungle_nnue.relation_study.committed_config', return_value=original):
            self.assertEqual(layout(config(ROOT, Path('unused'))), (['dedup', 'terrain'], 512))
        for field, value in [('hidden', 128), ('hidden', True), ('modes', ['terrain']),
                             ('limits', {'seconds': 7201, 'artifact_bytes': 3000000000})]:
            bad = copy.deepcopy(original); bad[field] = value
            with patch('jungle_nnue.relation_study.committed_config', return_value=bad):
                with self.assertRaises(ValueError): config(ROOT, Path('unused'))

    def test_original_h128_protocol_keeps_its_original_inventory(self):
        original = json.loads((ROOT / 'configs/experiments/pt-relation-study-v1.json').read_text())
        with patch('jungle_nnue.relation_study.committed_config', return_value=original):
            modes, hidden = layout(config(ROOT, Path('unused')))
        self.assertEqual(hidden, 128)
        self.assertEqual(modes, ['none', 'full', 'dedup', 'relative', 'terrain'])

    def test_h512_front_reaches_training_and_independent_forward(self):
        torch.set_num_threads(2)
        model = RelationNetwork({'hidden': 512, 'mode': 'terrain', 'mirror': True}, seed=1729)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1906147)
        self.assertEqual(model.fc0.in_features, 529)
        board = [0] * 63; board[21] = 6; board[24] = -2
        rows = [observation(Position(tuple(board), 1, 0, 0), check_terminal=False)]
        inputs = batch(rows, model.spec)
        with torch.no_grad():
            model.pieces.weight[1008:].fill_(.003)
        model(*inputs).square().sum().backward()
        self.assertGreater(float(model.pieces.weight.grad[1008:].abs().sum()), 0.)
        actual = probabilities(model, inputs)
        independent = probabilities(model, inputs, independent=True)
        np.testing.assert_allclose(actual, independent, atol=1e-6, rtol=0)

    def test_dedup_h512_has_its_own_front_dimensions(self):
        model = RelationNetwork({'hidden': 512, 'mode': 'dedup', 'mirror': True}, seed=1729)
        self.assertEqual(tuple(model.pieces.weight.shape), (19388, 512))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 9946595)


if __name__ == '__main__':
    unittest.main()
