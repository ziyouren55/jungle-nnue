"""Independent risks in the frozen multisource Terra training protocol."""
import copy
import unittest

import numpy as np
import torch

from jungle_nnue.brainking_terra_study import (SCHEMA, TRAINING, CHECKPOINTS,
    validate_protocol, sample_schedule, exposure, fit, source_probe_indices,
    _decision_metrics, _validate_trial_identity, _error)


def protocol():
    return {"schema": SCHEMA, "widths": [128, 512], "conditions": ["B50", "B50C100"],
            "seeds": [1729, 1730, 1731], "checkpoints": CHECKPOINTS,
            "training": copy.deepcopy(TRAINING), "output": "artifacts/runs/brainking-terra/v1",
            "limits": {"seconds": 7200, "artifact_bytes": 2000000000},
            "verification_seconds": 900, "baselines": {"128": {}, "512": {}}}


def source_rows():
    return [{"id": "a", "group_id": "short", "weight": 100.},
            {"id": "b", "group_id": "long", "weight": 1.},
            {"id": "c", "group_id": "long", "weight": 3.}]


class BrainKingTerraStudyTests(unittest.TestCase):
    def test_component_mass_domain_accounting_and_nested_width_schedules(self):
        rows = {d: source_rows() for d in ("natural", "brainking", "restart")}
        solo = sample_schedule(rows, "B50", 1729, 4096)
        joint = sample_schedule(rows, "B50C100", 1729, 4096)
        self.assertEqual({k: tuple(v.shape) for k, v in solo.items()},
                         {"natural": (4096, 16), "brainking": (4096, 48)})
        self.assertEqual({k: tuple(v.shape) for k, v in joint.items()},
                         {"natural": (4096, 16), "brainking": (4096, 32), "restart": (4096, 16)})
        self.assertTrue(torch.equal(solo["natural"], joint["natural"]))
        self.assertTrue(torch.equal(solo["brainking"][:, :32], joint["brainking"]))
        again = sample_schedule(rows, "B50C100", 1729, 4096)
        self.assertTrue(all(torch.equal(joint[d], again[d]) for d in joint))
        # A one-row component and a two-row component each receive half the mass;
        # the two rows split their component's half in a 1:3 ratio.
        for domain, indices in joint.items():
            mass = np.bincount(indices.numpy().ravel(), minlength=3) / indices.numel()
            np.testing.assert_allclose(mass, [.5, .125, .375], atol=.008, rtol=0)
        selected = exposure(joint, rows, 96)
        self.assertEqual({k: v["samples"] for k, v in selected.items()},
                         {"natural": 1536, "brainking": 3072, "restart": 1536})
        self.assertTrue(all(v["components_seen"] == 2 and v["pool_rows"] == 3 for v in selected.values()))

    def test_loss_does_not_apply_component_or_source_weights_twice(self):
        class Bias(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.logits = torch.nn.Parameter(torch.zeros(3))
            def forward(self, x):
                return self.logits.expand(len(x), 3)
        model = Bias()
        targets = {"natural": [1., 0., 0.], "brainking": [0., 1., 0.], "restart": [0., 0., 1.]}
        weights = {"natural": 1000., "brainking": 1., "restart": .001}
        data = {d: ((torch.zeros(1, 1),), torch.tensor([q]), torch.tensor([weights[d]]))
                for d, q in targets.items()}
        schedules = {d: torch.zeros((1, n), dtype=torch.long)
                     for d, n in (("natural", 16), ("brainking", 32), ("restart", 16))}
        observed = []
        fit(model, data, schedules, [0, 1], observed.append, float("inf"))
        self.assertEqual(observed, [0, 1])
        np.testing.assert_allclose(model.logits.grad.numpy(), [1 / 12, -1 / 6, 1 / 12], atol=1e-7, rtol=0)
        self.assertGreater(float(model.logits[1].detach()), float(model.logits[0].detach()))
        schedules["natural"] = torch.zeros((1, 32), dtype=torch.long)
        schedules["brainking"] = torch.zeros((1, 16), dtype=torch.long)
        with self.assertRaises(ValueError):
            fit(model, data, schedules, [0, 1], observed.append, float("inf"))

    def test_protocol_and_selected_binding_reject_silent_changes(self):
        original = protocol(); self.assertEqual(validate_protocol(original), original)
        bad_values = [("widths", [True, 512]), ("widths", [128]),
                      ("conditions", ["B50C100", "B50"]), ("modes", ["dedup"]),
                      ("limits", {"seconds": 7201, "artifact_bytes": 2000000000})]
        for field, value in bad_values:
            bad = copy.deepcopy(original); bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_protocol(bad)
        bad = copy.deepcopy(original); bad["training"]["mixed_batches"]["B50"]["natural"] = 32
        with self.assertRaises(ValueError): validate_protocol(bad)
        binding = {"protocol_sha256": "frozen", "mode": "terrain", "hidden": 128,
                   "condition": "B50", "seed": 1729, "step": 384}
        trial = {"hidden": 128, "mode": "terrain", "data_condition": "B50", "seed": 1729,
                 "selected_step": 384, "optimization_steps": 24576, "binding": binding,
                 "spec": {"hidden": 128, "mode": "terrain", "mirror": True}}
        _validate_trial_identity(trial, "frozen")
        for field, value in (("hidden", 512), ("selected_step", 385), ("seed", 1732)):
            bad = copy.deepcopy(trial); bad[field] = value
            with self.assertRaises(ValueError): _validate_trial_identity(bad, "frozen")
        rows = {"natural": source_rows(), "brainking": source_rows()}
        rows["brainking"][0]["weight"] = 0
        with self.assertRaises(ValueError): sample_schedule(rows, "B50", 1729, 1)

    def test_curve_probe_is_bounded_and_keeps_whole_components(self):
        rows = [{"id": str(i), "group_id": g, "weight": 1.}
                for i, g in enumerate(["large"] * 20 + ["a"] * 2 + ["b"] * 3 + ["c"])]
        indices = source_probe_indices(rows, maximum_components=2, maximum_rows=5)
        self.assertLessEqual(len(indices), 5)
        groups = {rows[i]["group_id"] for i in indices}
        self.assertNotIn("large", groups)
        self.assertLessEqual(len(groups), 2)
        self.assertEqual(indices, [i for i, r in enumerate(rows) if r["group_id"] in groups])

    def test_saved_decision_receipt_uses_component_equal_tie_regret(self):
        rows = [{"id": x} for x in "abcd"]
        p = np.array([[.5, .5, 0], [.5, .5, 0], [.75, .25, 0], [.25, .75, 0]])
        decisions = [{"children": list("ab"), "group_id": "one", "all_children_nonterminal": True,
                      "gap": .5, "parent_utilities": [.7, .2]},
                     {"children": list("cd"), "group_id": "two", "all_children_nonterminal": True,
                      "gap": .7, "parent_utilities": [.9, .2]}]
        result = _decision_metrics(rows, p, decisions)
        self.assertEqual(result["decision_groups"], 2)
        self.assertEqual(result["components"], 2)
        self.assertAlmostEqual(result["teacher_utility_regret"], .475)
        self.assertAlmostEqual(result["top_choice_accuracy"], .25)
        self.assertAlmostEqual(result["prediction_tie_fraction"], .5)
        with self.assertRaises(ValueError):
            _error({"teacher_utility_regret": .475}, {"teacher_utility_regret": float("nan")})


if __name__ == "__main__":
    unittest.main()
