"""BrainKing selection identity, historical evidence and equal-condition risks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine import misty_match_experiment
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Position, Move
from jungle_nnue.engine.relation_misty import TIERS
from jungle_nnue.brainking_terra_matches import (TRAINING_SCHEMA, VERIFICATION_SCHEMA, DIRECT_SCHEMA,
    MISTY_SCHEMA, CONDITIONS, HIDDEN, SEEDS, SEARCH, TIMED_SEARCH, REFEREE, model_name,
    brainking_players, verified_brainking, direct_pairs, student_names, validate_protocol,
    load_brainking_openings, extend_exclusions, paired_misty, _all_selections)
from jungle_nnue.restart_matches import inventory, make_openings, _family


def training():
    result = {"schema": TRAINING_SCHEMA, "protocol_sha256": "a" * 64, "trials": []}
    for hidden in HIDDEN:
        for condition in CONDITIONS:
            for seed in SEEDS:
                result["trials"].append({"mode": "terrain", "hidden": hidden, "data_condition": condition,
                    "seed": seed, "spec": {"hidden": hidden, "mode": "terrain", "mirror": True},
                    "selected_step": 768, "optimization_steps": 24576,
                    "binding": {"protocol_sha256": result["protocol_sha256"], "mode": "terrain",
                                "hidden": hidden, "condition": condition, "seed": seed, "step": 768},
                    "path": f"{hidden}-{condition}-{seed}.json", "sha256": "b" * 64, "selected_sha256": "c" * 64})
    return result


def protocol(schema):
    cfg = {"schema": schema, "opening_seed": 73151280, "opening_count": 2, "opening_plies": 16,
           "referee": REFEREE, "noise": 0, "seed": 1729, "den_extension": False, "verification_seconds": 600}
    if schema == DIRECT_SCHEMA:
        cfg.update(pairs=direct_pairs(), search=SEARCH, match_seconds=1800, max_nodes=30000000, artifact_bytes=150000000)
    else:
        cfg.update(students={n: {"model": n, "search": "optimized", "limits": TIMED_SEARCH} for n in student_names()},
                   tiers=TIERS, probe_seconds=120, match_seconds=10800, max_nodes=6000000000, artifact_bytes=500000000)
    return cfg


def bound(root, path, value):
    (root / path).write_text(json.dumps(value))
    return {"path": path, "sha256": sha256_file(root / path)}


class BrainKingTerraMatchTests(unittest.TestCase):
    def test_twelve_unique_new_weights_cannot_change_width_recipe_or_selected_point(self):
        players = brainking_players(training())
        self.assertEqual(len(players), 12)
        self.assertIn("PT-Terra-H128-B50C100-seed1731", players)
        self.assertIn("PT-Terra-H512-B50-seed1729", players)
        for change in ("missing", "duplicate", "width", "recipe", "step", "mode", "budget"):
            result = training()
            if change == "missing": result["trials"].pop()
            elif change == "duplicate": result["trials"][-1] = result["trials"][0]
            elif change == "width": result["trials"][0]["binding"]["hidden"] = 512
            elif change == "recipe": result["trials"][0]["binding"]["condition"] = "C100"
            elif change == "step": result["trials"][0]["selected_step"] = 1536
            elif change == "mode": result["trials"][0]["mode"] = "dedup"
            else: result["trials"][0]["optimization_steps"] = 6144
            with self.assertRaises(ValueError): brainking_players(result)

    def test_foreign_training_receipt_rejected_before_reading_any_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); result = bound(root, "result.json", training())
            for change in ("foreign", "count", "schema", "failed"):
                receipt = {"schema": VERIFICATION_SCHEMA, "passed": True, "trajectories": 12,
                           "training_result_sha256": result["sha256"]}
                if change == "foreign": receipt["training_result_sha256"] = "d" * 64
                elif change == "count": receipt["trajectories"] = 18
                elif change == "schema": receipt["schema"] = "jungle-relation-verification-v1"
                else: receipt["passed"] = False
                checked = bound(root, "receipt.json", receipt)
                with self.assertRaisesRegex(ValueError, "matching verified frozen"):
                    verified_brainking(root, result, checked)

    def test_baselines_keep_only_six_terra_c100_weights_after_full_old_checks(self):
        cfg = {"baselines": {str(h): {"result": {"path": f"{h}.json"}, "verification": {"path": f"{h}-checked.json"}}
                             for h in HIDDEN}, "training_result": {}, "training_verification": {}}
        def previous(root, result, verification, hidden):
            players = {model_name(hidden, "C100", s): {"path": f"{hidden}-{s}"} for s in SEEDS}
            players["PT-Dedup-H512-C100-seed1729"] = {"path": "unused"}
            return {"trials": []}, players
        with patch("jungle_nnue.brainking_terra_matches.verified_brainking", return_value=(training(), brainking_players(training()))), \
             patch("jungle_nnue.brainking_terra_matches.verified_training", side_effect=previous) as verify:
            _, players, results = _all_selections(Path("."), cfg)
        self.assertEqual(len(players), 18); self.assertEqual(len(results), 3)
        self.assertEqual([call.args[-1] for call in verify.call_args_list], [128, 512])
        self.assertNotIn("PT-Dedup-H512-C100-seed1729", players)

    def test_direct_and_misty_inventory_fix_time_controls_and_old_comparators(self):
        direct = protocol(DIRECT_SCHEMA); misty = protocol(MISTY_SCHEMA)
        validate_protocol(direct); validate_protocol(misty)
        self.assertEqual(len(inventory(direct)), 32)
        self.assertEqual(len(misty_match_experiment.inventory(misty)), 96)
        self.assertIn(model_name(128, "C100"), misty["students"])
        self.assertIn(model_name(512, "C100"), misty["students"])
        for schema, change in ((DIRECT_SCHEMA, "pair"), (DIRECT_SCHEMA, "depth"),
                               (MISTY_SCHEMA, "time"), (MISTY_SCHEMA, "opponent"), (MISTY_SCHEMA, "seed")):
            bad = copy.deepcopy(protocol(schema))
            if change == "pair": bad["pairs"].pop()
            elif change == "depth": bad["search"]["max_depth"] = 4
            elif change == "time": next(iter(bad["students"].values()))["limits"]["time_limit"] = .1
            elif change == "opponent": bad["tiers"]["Misty-T100"]["movetime"] = 1000
            else: bad["seed"] = 1730
            with self.assertRaises(ValueError): validate_protocol(bad)

    def test_opening_recipe_hash_and_family_exclusion_are_enforced(self):
        cfg = protocol(MISTY_SCHEMA)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg["forbidden"] = bound(root, "excluded.json", {"schema": "jungle-misty-scale-opening-exclusion-v1",
                "families": [], "public_prefix_plies": 8, "confirmation_opened": False})
            openings = make_openings(cfg); cfg["openings"] = bound(root, "openings.json", openings)
            with patch("jungle_nnue.brainking_terra_matches._prepared"):
                self.assertEqual(load_brainking_openings(root, cfg), openings)
                excluded = {_family(p) for item in openings["games"] for p in Game.replay(item["log"]).positions[9:]}
                cfg["forbidden"] = bound(root, "excluded.json", {"schema": "jungle-misty-scale-opening-exclusion-v1",
                    "families": sorted(excluded), "public_prefix_plies": 8, "confirmation_opened": False})
                with self.assertRaisesRegex(ValueError, "recipe or exclusion"):
                    load_brainking_openings(root, cfg)
                (root / "openings.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "bound file changed"):
                    load_brainking_openings(root, cfg)

    def test_previous_132_verified_records_extend_only_after_public_prefix(self):
        board = [0] * 63; board[10] = 1; board[52] = -1
        game = Game(Position(tuple(board), 1, 390, 190))
        for i in range(10):
            game.push(Move(*((10, 11), (52, 53), (11, 10), (53, 52))[i % 4]))
        self.assertIsNotNone(game.to_dict()["result"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); item = bound(root, "game.json", {"complete": True, "log": game.to_dict()})
            base = bound(root, "base.json", {"schema": "jungle-misty-scale-opening-exclusion-v1",
                "families": [], "public_prefix_plies": 8, "confirmation_opened": False})
            sources = []
            for kind, count in (("direct", 36), ("misty", 96)):
                result = bound(root, kind + ".json", {"schema": "jungle-relation-width-direct-result-v1" if kind == "direct"
                    else "jungle-misty-ladder-matches-v1", "complete": True, "games": [{**item, "complete": True} for _ in range(count)]})
                receipt = bound(root, kind + "-checked.json", {"schema": "jungle-relation-width-direct-analysis-v1" if kind == "direct"
                    else "jungle-misty-ladder-verification-v1", "complete": True, "verified_saved_records": True,
                    "games": count, "result_sha256": result["sha256"]})
                sources.append({"kind": kind, "result": result, "verification": receipt})
            out = extend_exclusions(root, base, sources)
            self.assertEqual(out["additional_games_read"], 132)
            self.assertEqual(out["additional_nonpublic_states_read"], 264)
            self.assertEqual(set(out["families"]), {_family(p) for p in game.positions[9:]})
            self.assertEqual(out["label_files_read"], 0)
            (root / "game.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "bound file changed"):
                extend_exclusions(root, base, sources)

    def test_paired_misty_uses_same_tier_opening_color_and_includes_old_c100(self):
        cfg = protocol(MISTY_SCHEMA); first = model_name(512, "B50C100"); second = model_name(512, "C100")
        games = []
        for assignment in misty_match_experiment.inventory(cfg):
            student = assignment["student"]; score = 1 if student == first else 0 if student == second else .5
            winner = None if score == .5 else (1 if assignment["black"] == student else -1) * (1 if score else -1)
            games.append({**assignment, "complete": True, "result": {"winner": winner}})
        paired = paired_misty(games, TIERS)
        comparison = paired[first + " minus " + second]
        self.assertEqual(comparison["comparisons"], 16); self.assertEqual(comparison["mean_score_delta"], 1.)
        self.assertEqual(len(paired), 9)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            paired_misty(games + [games[0]], TIERS)

    def test_new_schema_has_narrow_dispatch_without_changing_old_contracts(self):
        cfg = protocol(MISTY_SCHEMA)
        with patch.object(misty_match_experiment, "committed_config", return_value=cfg), \
             patch.object(misty_match_experiment, "probe", return_value={"complete": True}) as probe:
            self.assertTrue(misty_match_experiment.run(Path("."), Path("config.json"), "probe")["complete"])
            probe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
