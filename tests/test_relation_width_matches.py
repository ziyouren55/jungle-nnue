"""Width identity, frozen receipts, fair inventories and opening isolation risks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine import misty_match_experiment
from jungle_nnue.engine.relation_misty import TIERS
from jungle_nnue.relation_width_matches import (TRAINING_SCHEMA, DIRECT_SCHEMA, MISTY_SCHEMA,
    MODES, CONDITIONS, SEARCH, TIMED_SEARCH, REFEREE, model_name, width_players,
    verified_training, direct_pairs, validate_protocol, load_width_openings)
from jungle_nnue.restart_matches import inventory, make_openings


def training(hidden):
    modes = tuple(MODES) if hidden == 512 else ("none", "full", "dedup", "relative", "terrain")
    result = {"schema": TRAINING_SCHEMA if hidden == 512 else "jungle-relation-training-result-v1",
              "protocol_sha256": "a" * 64, "trials": []}
    for mode in modes:
        for condition in CONDITIONS:
            for seed in (1729, 1730, 1731):
                binding = {"protocol_sha256": result["protocol_sha256"], "mode": mode,
                           "condition": condition, "seed": seed, "step": 768}
                if hidden == 512:
                    binding["hidden"] = hidden
                result["trials"].append({"mode": mode, "data_condition": condition, "seed": seed,
                    "selected_step": 768, "spec": {"hidden": hidden, "mode": mode, "mirror": True},
                    "binding": binding, "optimization_steps": 24576,
                    "path": f"{mode}-{hidden}-{condition}-{seed}.json", "sha256": "b" * 64,
                    "selected_sha256": "c" * 64})
    return result


def protocol(schema):
    cfg = {"schema": schema, "opening_count": 2, "opening_plies": 16, "opening_seed": 73151270,
           "referee": REFEREE, "den_extension": False, "noise": 0, "seed": 1729,
           "verification_seconds": 600}
    if schema == DIRECT_SCHEMA:
        cfg.update(pairs=direct_pairs(), search=SEARCH, match_seconds=1800, max_nodes=30000000,
                   artifact_bytes=150000000)
    else:
        cfg.update(students={model_name(m, 512, c): {"model": model_name(m, 512, c),
                    "search": "optimized", "limits": TIMED_SEARCH} for m in MODES for c in CONDITIONS},
                   tiers=TIERS, match_seconds=10800, max_nodes=6000000000, artifact_bytes=500000000,
                   probe_seconds=120)
    return cfg


class RelationWidthMatchTests(unittest.TestCase):
    def test_all_new_and_historical_selections_have_explicit_width_names(self):
        new = width_players(training(512), 512); old = width_players(training(128), 128)
        self.assertEqual(len(new), 18); self.assertEqual(len(old), 18)
        self.assertFalse(set(new).intersection(old))
        self.assertIn("PT-Terra-H512-C100-seed1731", new)
        self.assertIn("PT-Dedup-H128-N-seed1729", old)
        for change in ("duplicate", "missing", "width", "step", "budget"):
            bad = training(512)
            if change == "duplicate": bad["trials"][-1] = bad["trials"][0]
            elif change == "missing": bad["trials"].pop()
            elif change == "width": bad["trials"][0]["binding"]["hidden"] = 128
            elif change == "step": bad["trials"][0]["selected_step"] = 1536
            else: bad["trials"][0]["optimization_steps"] = 6144
            with self.assertRaises(ValueError): width_players(bad, 512)

    def test_foreign_or_incomplete_receipt_rejected_before_weight_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); result = root / "result.json"; receipt = root / "receipt.json"
            result.write_text(json.dumps(training(512)))
            bound = {"path": "result.json", "sha256": sha256_file(result)}
            for change in ("foreign", "count", "failed", "schema"):
                verified = {"schema": "jungle-relation-verification-v1", "passed": True,
                            "trajectories": 18, "training_result_sha256": bound["sha256"]}
                if change == "foreign": verified["training_result_sha256"] = "d" * 64
                elif change == "count": verified["trajectories"] = 45
                elif change == "failed": verified["passed"] = False
                else: verified["schema"] = "unrelated"
                receipt.write_text(json.dumps(verified))
                with self.assertRaisesRegex(ValueError, "matching verified frozen"):
                    verified_training(root, bound, {"path": "receipt.json", "sha256": sha256_file(receipt)}, 512)

    def test_direct_inventory_compares_both_widths_and_relations_on_all_scales(self):
        cfg = protocol(DIRECT_SCHEMA); validate_protocol(cfg)
        self.assertEqual(len(cfg["pairs"]), 9); self.assertEqual(len(inventory(cfg)), 36)
        for c in CONDITIONS:
            self.assertIn([model_name("dedup", 512, c), model_name("terrain", 512, c)], cfg["pairs"])
            for m in MODES:
                self.assertIn([model_name(m, 512, c), model_name(m, 128, c)], cfg["pairs"])
        bad = copy.deepcopy(cfg); bad["search"]["max_depth"] = 4
        with self.assertRaises(ValueError): validate_protocol(bad)

    def test_misty_has_six_equal_time_students_and_unchanged_four_tiers(self):
        cfg = protocol(MISTY_SCHEMA); validate_protocol(cfg)
        self.assertEqual(len(misty_match_experiment.inventory(cfg)), 96)
        for change in ("time", "tier", "seed", "count", "extension", "budget"):
            bad = copy.deepcopy(cfg)
            if change == "time": next(iter(bad["students"].values()))["limits"]["time_limit"] = .1
            elif change == "tier": bad["tiers"]["Misty-T100"]["movetime"] = 1000
            elif change == "seed": bad["seed"] = 1730
            elif change == "count": bad["opening_count"] = 4
            elif change == "extension": bad["den_extension"] = True
            else: bad["probe_seconds"] = 121
            with self.assertRaises(ValueError): validate_protocol(bad)

    def test_bound_openings_are_reconstructed_and_recipe_drift_is_rejected(self):
        cfg = protocol(MISTY_SCHEMA)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root / "exclusions.json"
            path.write_text(json.dumps({"schema": "jungle-misty-scale-opening-exclusion-v1",
                "families": [], "public_prefix_plies": 8, "confirmation_opened": False}))
            cfg["forbidden"] = {"path": path.name, "sha256": sha256_file(path)}
            openings = make_openings(cfg); path = root / "openings.json"
            path.write_text(json.dumps(openings)); cfg["openings"] = {"path": path.name, "sha256": sha256_file(path)}
            with patch("jungle_nnue.relation_width_matches._prepared"):
                self.assertEqual(load_width_openings(root, cfg), openings)
                bad = dict(cfg, opening_seed=73151280)
                with self.assertRaisesRegex(ValueError, "recipe or isolation"):
                    load_width_openings(root, bad)
                path.write_text("{}")
                with self.assertRaisesRegex(ValueError, "bound file changed"):
                    load_width_openings(root, cfg)

    def test_new_misty_schema_dispatches_to_width_validator(self):
        cfg = protocol(MISTY_SCHEMA)
        with patch.object(misty_match_experiment, "committed_config", return_value=cfg), \
             patch.object(misty_match_experiment, "probe", return_value={"complete": True}) as probe:
            result = misty_match_experiment.run(Path("."), Path("config.json"), "probe")
            self.assertTrue(result["complete"]); probe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
