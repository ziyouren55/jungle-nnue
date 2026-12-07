"""Saved-prediction verification, descriptive CE comparisons and a small match batch."""

import csv
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data.development import sha256_file
from .data.supervision_study import group_mass
from .engine.context import observation
from .engine.game import Game
from .large_data_training import load
from .leaf_transfer_matches import play_game, audit_game, game_metrics
from .pikafish_transfer.relation_evaluator import RelationFastEvaluator
from .pikafish_transfer.relation_model import RelationNetwork, RelationCPU
from .relation_study import config, metadata, layout, WIDTH_SCHEMA, MODES, CONDITIONS
from .restart_matches import make_openings, inventory, summarize
from .supervision_training import digest_state
from .engine.teacher import write_json


def predictions(path, rows):
    with gzip.open(path, "rt") as stream:
        value = json.load(stream)
    if value["ids"] != [r["id"] for r in rows]:
        raise ValueError("saved prediction membership differs")
    p = np.asarray(value["probabilities"], dtype=np.float64)
    if (p.shape != (len(rows), 3) or not np.isfinite(p).all() or (p < 0).any()
            or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)):
        raise ValueError("invalid saved probabilities")
    return p


def independent_metrics(rows, p):
    """Vector equations with independently normalized component mass."""
    q = np.asarray([r["target_wld"] for r in rows])
    mass = np.asarray(group_mass(rows))
    ce = float(np.dot(mass, -(q * np.log(np.maximum(p, 1e-12))).sum(1)))
    entropy = float(np.dot(mass, -(q * np.log(np.maximum(q, 1e-12))).sum(1)))
    mse = float(np.dot(mass, ((p[:, 0] - p[:, 1]) - (q[:, 0] - q[:, 1])) ** 2))
    return {"teacher_cross_entropy": ce, "teacher_entropy": entropy,
            "teacher_kl": ce - entropy, "utility_mse": mse}


def verify(root, protocol):
    root = Path(root); cfg = config(root, protocol)
    modes, hidden = layout(cfg)
    planned = len(modes) * len(CONDITIONS) * len(cfg["seeds"])
    base = root / cfg["output"] / "training"
    result = json.loads((base / "result.json").read_text())
    current = metadata(root, root / protocol)
    if result["code_sha256"] != current["code_sha256"] or result["protocol_sha256"] != current["protocol_sha256"]:
        raise ValueError("training source/protocol changed")
    expected = {(m, c, s) for m in modes for c in CONDITIONS for s in cfg["seeds"]}
    if len(result["trials"]) != planned or {(t["mode"], t["data_condition"], t["seed"]) for t in result["trials"]} != expected:
        raise ValueError("all declared trajectories are required")
    started = time.perf_counter(); deadline = started + cfg["verification_seconds"]
    rows, _, _ = load(root, cfg); maximum = 0.; curves = forwards = saved_rows = 0
    for trial in result["trials"]:
        if trial["spec"] != {"hidden": hidden, "mode": trial["mode"], "mirror": True}:
            raise ValueError("selected model width or representation differs")
        if time.perf_counter() >= deadline:
            raise TimeoutError("verification budget exceeded")
        for field in ("path", "checkpoint_path", "curve_path"):
            if sha256_file(root / trial[field]) != trial[field.replace("path", "sha256")]:
                raise ValueError("selected artifacts changed")
        folder = (root / trial["path"]).parent
        curve = json.loads((root / trial["curve_path"]).read_text())
        if [e["step"] for e in curve] != cfg["checkpoints"]:
            raise ValueError("checkpoint coverage differs")
        for entry in curve:
            p = predictions(folder / f"step{entry['step']}-dev.json.gz", rows["dev"])
            metrics = independent_metrics(rows["dev"], p)
            error = max(abs(metrics[k] - entry["scores"]["dev"]["metrics"][k]) for k in metrics)
            maximum = max(maximum, error); curves += 1
        earliest = min(curve, key=lambda e: e["scores"]["dev"]["metrics"]["teacher_kl"])["step"]
        if earliest != trial["selected_step"] or trial["optimization_steps"] != 24576:
            raise ValueError("selection/budget differs")
        cp = torch.load(root / trial["checkpoint_path"], weights_only=True, map_location="cpu")
        model = RelationNetwork(trial["spec"], seed=trial["seed"])
        expected_binding = {"protocol_sha256": result["protocol_sha256"], "mode": trial["mode"],
                            "condition": trial["data_condition"], "seed": trial["seed"],
                            "step": trial["selected_step"]}
        if cfg["schema"] == WIDTH_SCHEMA:
            expected_binding["hidden"] = hidden
        if (cp["spec"] != trial["spec"] or trial["binding"] != expected_binding
                or sum(p.numel() for p in model.parameters()) != trial["parameters"]
                or digest_state(model) != trial["initial_sha256"]):
            raise ValueError("checkpoint spec, initialization or declared binding differs")
        model.load_state_dict(cp["model"])
        if cp["binding"] != trial["binding"] or digest_state(model) != trial["selected_sha256"]:
            raise ValueError("checkpoint state/binding differs")
        doc = json.loads((root / trial["path"]).read_text())
        cpu = RelationCPU(doc)
        if doc["provenance"] != trial["binding"]:
            raise ValueError("export binding differs")
        for key, value in model.state_dict().items():
            if not np.array_equal(value.numpy().astype(np.float64), np.asarray(doc["weights"][key])):
                raise ValueError("export/checkpoint weights differ")
        rs = {"natural": rows["natural"], "dev": rows["dev"]}
        key = CONDITIONS[trial["data_condition"]]
        if key:
            rs["restart"] = rows[key]
        for domain, current_rows in rs.items():
            p = predictions(folder / (domain + "-predictions.json.gz"), current_rows)
            metrics = independent_metrics(current_rows, p)
            maximum = max(maximum, max(abs(metrics[k] - trial["scores"][domain]["metrics"][k]) for k in metrics))
            saved_rows += len(current_rows)
            for index in (0, len(current_rows) // 2, len(current_rows) - 1):
                maximum = max(maximum, float(np.max(np.abs(np.asarray(cpu.predict(current_rows[index])) - p[index]))))
                forwards += 1
    if maximum > 1e-5:
        raise ValueError("saved metrics/independent forward differ")
    report = {"schema": "jungle-relation-verification-v1", "passed": True,
              "training_result_sha256": sha256_file(base / "result.json"),
              "trajectories": planned, "curve_points_checked": curves,
              "selected_prediction_rows_checked": saved_rows, "portable_forwards": forwards,
              "max_error": maximum, "elapsed_seconds": time.perf_counter() - started}
    write_json(root / cfg["output"] / "verification.json", report)
    return report


def analyze(root, protocol):
    root = Path(root); cfg = config(root, protocol); base = root / cfg["output"]
    modes, hidden = layout(cfg)
    result = json.loads((base / "training/result.json").read_text())
    receipt = json.loads((base / "verification.json").read_text())
    if not receipt["passed"] or receipt["training_result_sha256"] != sha256_file(base / "training/result.json"):
        raise ValueError("training must be verified before analysis")
    summary = {}; selections = []; learning = []
    for mode in modes:
        summary[mode] = {}
        for condition in CONDITIONS:
            members = [t for t in result["trials"] if t["mode"] == mode and t["data_condition"] == condition]
            cell = {"parameters": members[0]["parameters"], "seeds": [t["seed"] for t in members],
                    "selected_steps": [t["selected_step"] for t in members], "domains": {}}
            for domain in members[0]["scores"]:
                cell["domains"][domain] = {k: float(np.mean([t["scores"][domain]["metrics"][k] for t in members]))
                    for k in ("teacher_cross_entropy", "teacher_entropy", "teacher_kl", "utility_mse")}
            cell["dev_ce_seed_sd"] = float(np.std([t["scores"]["dev"]["metrics"]["teacher_cross_entropy"] for t in members], ddof=1))
            cell["train_objective_ce"] = cell["domains"]["natural"]["teacher_cross_entropy"]
            if condition != "N":
                cell["train_objective_ce"] = .75 * cell["train_objective_ce"] + .25 * cell["domains"]["restart"]["teacher_cross_entropy"]
            cell["dev_minus_training_ce"] = cell["domains"]["dev"]["teacher_cross_entropy"] - cell["train_objective_ce"]
            cell["same_inventory_regret"] = float(np.mean([t["scores"]["dev"]["same_inventory_decisions"]["teacher_utility_regret"] for t in members]))
            summary[mode][condition] = cell
            for trial in members:
                selections.append({"mode": mode, "data": condition, "seed": trial["seed"],
                    "parameters": trial["parameters"], "selected_step": trial["selected_step"],
                    "dev_ce": trial["scores"]["dev"]["metrics"]["teacher_cross_entropy"],
                    "dev_kl": trial["scores"]["dev"]["metrics"]["teacher_kl"],
                    "natural_ce": trial["scores"]["natural"]["metrics"]["teacher_cross_entropy"],
                    "restart_ce": trial["scores"].get("restart", {}).get("metrics", {}).get("teacher_cross_entropy"),
                    "restart_rows_seen": trial["exposure"].get("restart", {}).get("unique_rows_seen", 0),
                    "model_path": trial["path"], "model_sha256": trial["sha256"]})
                for entry in json.loads((root / trial["curve_path"]).read_text()):
                    learning.append({"mode": mode, "data": condition, "seed": trial["seed"], "step": entry["step"],
                        "natural_ce": entry["scores"]["natural"]["metrics"]["teacher_cross_entropy"],
                        "dev_ce": entry["scores"]["dev"]["metrics"]["teacher_cross_entropy"],
                        "dev_kl": entry["scores"]["dev"]["metrics"]["teacher_kl"]})
    adjacent = (("terrain", "dedup"),) if hidden == 512 else (
        ("full", "none"), ("dedup", "full"), ("relative", "dedup"), ("terrain", "relative"))
    comparisons = {c: {a + "-" + b: summary[a][c]["domains"]["dev"]["teacher_cross_entropy"]
                       - summary[b][c]["domains"]["dev"]["teacher_cross_entropy"]
                       for a, b in adjacent}
                   for c in CONDITIONS}
    report = {"schema": "jungle-relation-analysis-v1", "summary": summary, "comparisons_dev_ce": comparisons,
              "scope": "observed development set; descriptive, no independent confirmation",
              "verification": receipt, "training_seconds": result["elapsed_seconds"],
              "optimization_steps": result["optimization_steps"],
              "training_result_sha256": receipt["training_result_sha256"]}
    output = base / "analysis"; output.mkdir(exist_ok=False)
    write_json(output / "summary.json", report)
    for name, records in (("models.csv", selections), ("learning-curves.csv", learning)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(records)
    return report


def matches(root, protocol):
    root = Path(root); cfg = config(root, protocol); base = root / cfg["output"]
    if layout(cfg)[1] != 128:
        raise ValueError("H512 matches require the separate committed width-match protocol")
    result = json.loads((base / "training/result.json").read_text())
    receipt = json.loads((base / "verification.json").read_text())
    if not receipt["passed"] or receipt["training_result_sha256"] != sha256_file(base / "training/result.json"):
        raise ValueError("verified frozen models required for matches")
    settings = cfg["matches"]; started = time.perf_counter(); deadline = started + settings["seconds"]
    forbidden = json.loads((root / settings["forbidden"]["path"]).read_text())
    if sha256_file(root / settings["forbidden"]["path"]) != settings["forbidden"]["sha256"]:
        raise ValueError("opening exclusions changed")
    pairs = [[m + "-" + c, "none-" + c] for c in CONDITIONS for m in MODES[1:]]
    match_cfg = {"opening_seed": settings["opening_seed"], "opening_count": 2,
                 "opening_plies": 16, "pairs": pairs}
    openings = make_openings(match_cfg, set(forbidden["families"]))
    output = base / "matches"; output.mkdir(exist_ok=False)
    write_json(output / "openings.json", openings)
    models = {}; portable = {}
    for t in result["trials"]:
        if t["seed"] != 1729:
            continue
        if sha256_file(root / t["path"]) != t["sha256"]:
            raise ValueError("model changed")
        name = t["mode"] + "-" + t["data_condition"]
        doc = json.loads((root / t["path"]).read_text())
        models[name] = RelationFastEvaluator(doc, {"kind": "relation-v3", **t["spec"]}, t["binding"])
        cpu = RelationCPU(doc)
        portable[name] = lambda position, cpu=cpu: (lambda p: p[0] - p[1])(cpu.predict(observation(position, check_terminal=False)))
    games = []; nodes = 0; audits = []
    for assignment in inventory(match_cfg):
        if time.perf_counter() + 30 >= deadline or nodes >= settings["nodes"]:
            break
        opening = openings["games"][assignment["opening_index"]]["log"]
        path = output / (assignment["id"] + ".json")
        saved, used = play_game(opening, assignment, models, settings["search"], deadline - 20,
                                settings["nodes"] - nodes, lambda partial: write_json(path, partial))
        nodes += used; write_json(path, saved)
        audited = audit_game(saved, opening, assignment, settings["search"], portable, deadline)
        audits.append(audited)
        write_json(output / (assignment["id"] + "-audit.json"), audited)
        games.append({**assignment, **game_metrics(saved), "sha256": sha256_file(path)})
        write_json(output / "progress.json", games)
        print(assignment["id"], assignment["pair"], saved["log"]["result"], flush=True)
        if not saved["complete"]:
            break
        if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > settings["artifact_bytes"]:
            raise ValueError("small-match storage budget exceeded")
    report = {"schema": "jungle-relation-matches-v1", "games": games, "summary": summarize(games, pairs),
              "planned_games": 48, "complete_games": sum(g["complete"] for g in games),
              "elapsed_seconds": time.perf_counter() - started, "nodes": nodes,
              "training_result_sha256": receipt["training_result_sha256"],
              "openings_sha256": sha256_file(output / "openings.json"), "audits": audits}
    write_json(output / "result.json", report)
    return report
