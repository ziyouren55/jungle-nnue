"""Independent risks: v2 compatibility, folding, spatial sharing and train/export wiring."""

import copy
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from jungle_nnue.engine.context import observation
from jungle_nnue.engine.rules import Position
from jungle_nnue.pikafish_transfer import relations_v3 as f
from jungle_nnue.pikafish_transfer.features import extract as old_extract, reflect_board
from jungle_nnue.pikafish_transfer.inference import TransferCPU
from jungle_nnue.pikafish_transfer.model import TransferNetwork, batch as old_batch
from jungle_nnue.pikafish_transfer.relation_evaluator import RelationFastEvaluator
from jungle_nnue.pikafish_transfer.relation_model import (RelationNetwork, RelationCPU, batch,
    export_document, fold_full, numpy_probabilities, tensors)


def row(pieces):
    board = [0] * 63
    for square, pc in pieces.items():
        board[square] = pc
    return {**observation(Position(tuple(board)), check_terminal=False),
            "target_wld": [.2, .7, .1], "weight": 1.}


class RelationV3Tests(unittest.TestCase):
    def test_old_ids_and_matched_initial_functions_mask_and_parameter_counts(self):
        records = [row({0: 1, 14: 2, 15: 8, 20: -3}), row({})]
        expected = {"none": 136291, "full": 3742819, "dedup": 2488931,
                    "relative": 250979, "terrain": 478819}
        reference = None
        for mode in f.MODES:
            spec = {"hidden": 128, "mode": mode, "mirror": False}
            model = RelationNetwork(spec, seed=1729)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected[mode])
            actual = model(*batch(records, spec)).detach().numpy()
            if reference is None:
                reference = actual
            np.testing.assert_array_equal(actual, reference)
            self.assertEqual(int(batch(records, spec)[0][0, 0, 0]), 0)
            self.assertEqual(float(batch(records, spec)[1][0, 0, 0]), 1.)
            if mode in ("none", "full"):
                old_spec = {"hidden": 128, "relations": "both" if mode == "full" else "none", "mirror": False}
                old = TransferNetwork(old_spec, seed=1729)
                for key, value in old.state_dict().items():
                    self.assertTrue(torch.equal(value, model.state_dict()[key]))
                for record in records:
                    self.assertEqual(old_extract(record, old_spec).views, f.extract(record, spec).views)

    def test_nonzero_folding_preserves_float32_and_float64_both_views(self):
        records = [row(p) for p in ({14: 2, 15: 8, 16: -1}, {21: 6, 24: 7},
                    {21: 6, 24: 7, 22: -1}, {57: 8, 58: -1}, {22: 1, 23: -1})]
        old_spec = {"hidden": 8, "relations": "both", "mirror": True}
        for dtype, tolerance in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
            source = TransferNetwork(old_spec, seed=17).to(dtype=dtype)
            generator = torch.Generator().manual_seed(991)
            with torch.no_grad():
                source.pieces.weight.normal_(0, .04, generator=generator)
                source.hidden_bias.fill_(.8)
            original = source.pieces.weight.detach().clone()
            folded = fold_full(source)
            def logits(model, inputs):
                return model(inputs[0], inputs[1].to(dtype), inputs[2].to(dtype)).detach().numpy()
            np.testing.assert_allclose(logits(source, old_batch(records, old_spec)),
                                       logits(folded, batch(records, folded.spec)), atol=tolerance, rtol=0)
            self.assertTrue(torch.equal(original, source.pieces.weight))

    def test_spatial_sharing_and_terrain_retention_do_not_change_geometry(self):
        a, b = row({14: 2, 15: -2}), row({42: 2, 43: -2})
        plain, trap = row({15: 2, 14: -2}), row({61: 2, 60: -2})
        def relations(record, mode):
            return {i for i in f.extract(record, {"hidden": 8, "mode": mode, "mirror": False}).views[0] if i >= 1008}
        self.assertNotEqual(relations(a, "full"), relations(b, "full"))
        self.assertEqual(relations(a, "relative"), relations(b, "relative"))
        self.assertEqual(relations(plain, "relative"), relations(trap, "relative"))
        self.assertNotEqual(relations(plain, "terrain"), relations(trap, "terrain"))
        for mode in f.MODES:
            spec = {"hidden": 8, "mode": mode, "mirror": True}
            reflected = {**trap, "board": list(reflect_board(trap["board"]))}
            self.assertEqual(f.extract(trap, spec).views, f.extract(reflected, spec).views)

    def test_gradients_restore_export_fast_oracle_and_version_rejection(self):
        records = [row({14: 2, 15: 8, 16: -1}), row({21: 6, 24: -5})]
        for mode in ("dedup", "relative", "terrain"):
            spec = {"hidden": 8, "mode": mode, "mirror": True}
            model = RelationNetwork(spec, seed=1729)
            with torch.no_grad():
                model.hidden_bias.fill_(.8)
            data = tensors(records, spec)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            loss = -(data[1] * model(*data[0]).log_softmax(1)).sum(1).mean()
            loss.backward()
            self.assertGreater(float(model.pieces.weight.grad[1008:].abs().sum()), 0.)
            optimizer.step()
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "checkpoint.pt"
                torch.save(model.state_dict(), path)
                restored = RelationNetwork(spec, seed=1)
                restored.load_state_dict(torch.load(path, weights_only=True))
                self.assertTrue(torch.equal(model(*data[0]), restored(*data[0])))
            doc = export_document(model, {"seed": 1729})
            self.assertIsNot(doc["encoding"], f.table(mode).contract)
            cpu = RelationCPU(doc)
            fast = RelationFastEvaluator(doc, {"kind": "relation-v3", **spec}, {"seed": 1729})
            independent = numpy_probabilities(model, data[0])
            np.testing.assert_allclose(model(*data[0]).softmax(1).detach().numpy(), independent, atol=1e-6, rtol=0)
            for i, record in enumerate(records):
                np.testing.assert_allclose(cpu.predict(record), independent[i], atol=1e-12, rtol=0)
                np.testing.assert_allclose(fast.predict(record), independent[i], atol=1e-12, rtol=0)
            with self.assertRaises(ValueError):
                TransferCPU(doc)
            for key, value in (("vocabulary_sha256", "wrong"), ("encoding", {}),
                               ("spec", {**spec, "mode": "full"})):
                bad = copy.deepcopy(doc); bad[key] = value
                with self.assertRaises(ValueError):
                    RelationCPU(bad)


if __name__ == "__main__":
    unittest.main()
