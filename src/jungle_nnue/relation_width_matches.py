"""Frozen H128/H512 relation comparisons and descriptive native Misty evidence."""
import csv
import json
from pathlib import Path
import statistics
import time

from .data.development import sha256_file
from .data.supervision_study import committed_config
from .engine.context import observation
from .engine.game import Game
from .engine.relation_misty import TIERS
from .engine.search_experiment import identity
from .leaf_transfer_matches import play_game, audit_game, game_metrics
from .restart_matches import _binding, _family, _write, make_openings, inventory, summarize

STUDY_SCHEMA = "jungle-relation-width-study-v1"
TRAINING_SCHEMA = "jungle-relation-width-training-result-v1"
DIRECT_SCHEMA = "jungle-relation-width-matches-v1"
MISTY_SCHEMA = "jungle-misty-relation-width-v1"
MODES = {"dedup": "Dedup", "terrain": "Terra"}
CONDITIONS = ("N", "C10", "C100")
SEEDS = (1729, 1730, 1731)
SEARCH = {"max_depth": 2, "max_nodes": 250000, "time_limit": 10}
TIMED_SEARCH = {"max_depth": 64, "max_nodes": 2000000, "time_limit": 1.}
REFEREE = "jungle-scoring0-draw-none-v1:400/200/NONE"


def model_name(mode, hidden, condition, seed=1729):
    return f"PT-{MODES[mode]}-H{hidden}-{condition}-seed{seed}"


def width_players(result, hidden):
    """Only consume selections already fixed by the complete training experiment."""
    modes = tuple(MODES) if hidden == 512 else ("none", "full", "dedup", "relative", "terrain")
    expected = {(m, c, s) for m in modes for c in CONDITIONS for s in SEEDS}
    trials = result["trials"]
    schema = TRAINING_SCHEMA if hidden == 512 else "jungle-relation-training-result-v1"
    if (hidden not in (128, 512) or result["schema"] != schema or len(trials) != len(expected)
            or {(t["mode"], t["data_condition"], t["seed"]) for t in trials} != expected):
        raise ValueError("require complete unique frozen width trajectories")
    players = {}
    for trial in trials:
        mode, condition, seed = trial["mode"], trial["data_condition"], trial["seed"]
        spec = {"hidden": hidden, "mode": mode, "mirror": True}
        expected_binding = {"protocol_sha256": result["protocol_sha256"], "mode": mode,
                            "condition": condition, "seed": seed, "step": trial["selected_step"]}
        if hidden == 512:
            expected_binding["hidden"] = 512
        if (trial["spec"] != spec or trial["binding"] != expected_binding
                or trial["optimization_steps"] != 24576):
            raise ValueError("width selected model identity or training budget differs")
        if mode in MODES:
            players[model_name(mode, hidden, condition, seed)] = {
                **{k: trial[k] for k in ("path", "sha256", "binding")},
                "spec": {"kind": "relation-v3", **spec},
                "state_sha256": trial["selected_sha256"]}
    return players


def verified_training(root, result_bound, verification_bound, hidden):
    result = json.loads(_binding(root, result_bound).read_text())
    checked = json.loads(_binding(root, verification_bound).read_text())
    players = width_players(result, hidden)
    if (checked.get("schema") != "jungle-relation-verification-v1" or not checked.get("passed")
            or checked.get("trajectories") != (18 if hidden == 512 else 45)
            or checked.get("training_result_sha256") != result_bound["sha256"]
            or result.get("git_dirty") or result.get("confirmation_opened")
            or result.get("new_teacher_calls", 0) != 0):
        raise ValueError("require matching verified frozen width training")
    return result, players


def _bound(root, path):
    return {"path": path, "sha256": sha256_file(root / path)}


def _prepared(root, cfg):
    report = json.loads(_binding(root, cfg["preparation"]).read_text())
    if (report["schema"] != "jungle-relation-width-match-preparation-v1"
            or not report["passed"] or any(cfg[k] != report[k] for k in
                ("training_protocol", "training_result", "training_verification", "baseline_result",
                 "baseline_verification", "players", "forbidden", "openings", "opening_seed",
                 "opening_count", "opening_plies"))):
        raise ValueError("width match preparation identity differs")
    study = json.loads(_binding(root, cfg["training_protocol"]).read_text())
    if (study["schema"] != STUDY_SCHEMA or study["hidden"] != 512
            or any(study[k] != cfg[k] for k in ("baseline_result", "baseline_verification"))
            or cfg["training_result"]["path"] != study["output"] + "/training/result.json"
            or cfg["training_verification"]["path"] != study["output"] + "/verification.json"):
        raise ValueError("prepared width training protocol differs")
    current = {p.relative_to(root).as_posix(): sha256_file(p)
               for p in (root / "src/jungle_nnue").rglob("*.py")}
    if report["code_sha256"] != current:
        raise ValueError("width match code changed since preparation")
    return report


def load_width_models(root, cfg, names=None):
    """Bind all selections; instantiate only players needed by this match stage."""
    from .pikafish_transfer.relation_evaluator import RelationFastEvaluator
    from .pikafish_transfer.relation_model import RelationCPU
    _prepared(root, cfg)
    new, players = verified_training(root, cfg["training_result"], cfg["training_verification"], 512)
    _, previous = verified_training(root, cfg["baseline_result"], cfg["baseline_verification"], 128)
    players.update(previous)
    if cfg["players"] != players or new["protocol_sha256"] != cfg["training_protocol"]["sha256"]:
        raise ValueError("match players differ from verified frozen selections")
    core = [*sorted((root / "src/jungle_nnue/pikafish_transfer").glob("*.py")),
            *[root / "src/jungle_nnue/engine" / p for p in
              ("rules.py", "context.py", "search.py", "optimized_search.py")]]
    if any(new["code_sha256"].get(p.relative_to(root).as_posix()) != sha256_file(p) for p in core):
        raise ValueError("model/rule/search code differs from frozen width training")
    names = tuple(cfg["students"]) if names is None else tuple(names)
    evaluators = {}; portable = {}
    for name in names:
        item = players[name]; document = json.loads(_binding(root, item).read_text())
        evaluators[name] = RelationFastEvaluator(document, item["spec"], item["binding"])
        portable[name] = RelationCPU(document)
    return evaluators, portable


def direct_pairs():
    return [[model_name("dedup", 512, c), model_name("terrain", 512, c)] for c in CONDITIONS] + [
        [model_name(m, 512, c), model_name(m, 128, c)] for c in CONDITIONS for m in MODES]


def validate_protocol(cfg):
    if (cfg.get("schema") not in (DIRECT_SCHEMA, MISTY_SCHEMA)
            or cfg["opening_seed"] != 73151270 or cfg["opening_count"] != 2
            or cfg["opening_plies"] != 16 or cfg["referee"] != REFEREE
            or cfg["den_extension"] is not False or cfg["noise"] != 0 or cfg["seed"] != 1729):
        raise ValueError("unexpected frozen width opening/rule contract")
    if cfg["schema"] == DIRECT_SCHEMA:
        if (cfg["pairs"] != direct_pairs() or cfg["search"] != SEARCH
                or not 0 < cfg["match_seconds"] <= 1800 or not 0 < cfg["max_nodes"] <= 30000000
                or not 0 < cfg["artifact_bytes"] <= 150000000
                or not 0 < cfg["verification_seconds"] <= 600):
            raise ValueError("unexpected common-depth width comparison or budget")
    else:
        expected = {model_name(m, 512, c) for m in MODES for c in CONDITIONS}
        if (set(cfg["students"]) != expected or cfg["tiers"] != TIERS
                or any(v != {"model": k, "search": "optimized", "limits": TIMED_SEARCH}
                       for k, v in cfg["students"].items())
                or not 0 < cfg["match_seconds"] <= 10800 or not 0 < cfg["max_nodes"] <= 6000000000
                or not 0 < cfg["artifact_bytes"] <= 500000000
                or not 0 < cfg["probe_seconds"] <= 120 or not 0 < cfg["verification_seconds"] <= 600):
            raise ValueError("unexpected one-second width Misty inventory or budget")


def load_width_openings(root, cfg):
    _prepared(root, cfg)
    forbidden = json.loads(_binding(root, cfg["forbidden"]).read_text())
    openings = json.loads(_binding(root, cfg["openings"]).read_text())
    if (forbidden["schema"] != "jungle-misty-scale-opening-exclusion-v1"
            or forbidden["public_prefix_plies"] != 8 or forbidden["confirmation_opened"]
            or make_openings(cfg, set(forbidden["families"])) != openings):
        raise ValueError("frozen width opening recipe or isolation differs")
    return openings


def _exclusions(root, base_bound, sources):
    base = json.loads(_binding(root, base_bound).read_text())
    if (base["schema"] != "jungle-misty-scale-opening-exclusion-v1"
            or base["public_prefix_plies"] != 8 or base["confirmation_opened"]):
        raise ValueError("base width opening isolation differs")
    families = set(base["families"]); inputs = []; states = 0
    for source in sources:
        result = json.loads(_binding(root, source["result"]).read_text())
        checked = json.loads(_binding(root, source["verification"]).read_text())
        if (not result["complete"] or not checked["verified_saved_records"]
                or checked["result_sha256"] != source["result"]["sha256"]
                or checked["games"] != len(result["games"])):
            raise ValueError("require verified completed prior Misty games")
        for item in result["games"]:
            if not item["complete"]:
                raise ValueError("unexpected unfinished historical width exclusion game")
            positions = Game.replay(json.loads(_binding(root, item).read_text())["log"]).positions[9:]
            families.update(_family(p) for p in positions); states += len(positions)
            inputs.append({"path": item["path"], "sha256": item["sha256"]})
    return {"schema": "jungle-misty-scale-opening-exclusion-v1", "base": base_bound,
            "sources": sources, "source_inputs": inputs, "families": sorted(families),
            "base_family_count": len(base["families"]), "additional_games_read": len(inputs),
            "additional_nonpublic_states_read": states, "public_prefix_plies": 8,
            "teacher_calls": 0, "confirmation_opened": False, "label_files_read": 0}


def prepare(root, protocol):
    """Write reviewable match configs to artifacts; caller commits copies before runs."""
    root = Path(root); protocol = root / protocol if not Path(protocol).is_absolute() else Path(protocol)
    study = committed_config(root, protocol)
    if study["schema"] != STUDY_SCHEMA or study["hidden"] != 512:
        raise ValueError("unexpected width study preparation protocol")
    output = root / study["output"] / "preparation"
    if output.exists():
        raise ValueError("preserve previous width match preparation")
    started = time.perf_counter()
    training_result = _bound(root, study["output"] + "/training/result.json")
    training_verification = _bound(root, study["output"] + "/verification.json")
    new, players = verified_training(root, training_result, training_verification, 512)
    old, previous = verified_training(root, study["baseline_result"], study["baseline_verification"], 128)
    if new["protocol_sha256"] != sha256_file(protocol):
        raise ValueError("width training protocol binding differs")
    settings = study["matches"]; misty_settings = study["misty_settings"]
    if (settings["opening_seed"] != 73151270 or settings["opening_count"] != 2
            or settings["opening_plies"] != 16 or settings["model_seed"] != 1729
            or settings["search"] != SEARCH):
        raise ValueError("study direct match recipe differs")
    players.update(previous)
    # Existing selections remain unchanged; all selected artifact hashes are checked once here.
    for result in (new, old):
        for trial in result["trials"]:
            if trial["mode"] not in MODES:
                continue
            _binding(root, trial)
            for kind in ("checkpoint", "curve"):
                _binding(root, {"path": trial[kind + "_path"], "sha256": trial[kind + "_sha256"]})
    native_cfg = json.loads((root / "configs/experiments/pt-terrain-misty-1s-v1.json").read_text())
    sources = [{"result": _bound(root, "docs/experiments/" + name + "/matches.json"),
                "verification": _bound(root, "docs/experiments/" + name + "/verification.json")}
               for name in ("pt-relations-misty", "pt-terrain-misty-1s")]
    if settings["forbidden"] != native_cfg["forbidden"]:
        raise ValueError("width study must bind the latest 194523-family opening exclusions")
    exclusion = _exclusions(root, settings["forbidden"], sources)
    output.mkdir(parents=True)
    exclusion.update(record_date=study["record_date"], preparer_sha256=sha256_file(Path(__file__)))
    _write(output / "opening-exclusion.json", exclusion)
    common = {"record_date": study["record_date"], "training_protocol": _bound(root, protocol.relative_to(root).as_posix()),
              "training_result": training_result, "training_verification": training_verification,
              "baseline_result": study["baseline_result"], "baseline_verification": study["baseline_verification"],
              "players": players, "forbidden": _bound(root, (output / "opening-exclusion.json").relative_to(root).as_posix()),
              "opening_seed": 73151270, "opening_count": 2, "opening_plies": 16,
              "referee": REFEREE, "noise": 0, "seed": 1729, "den_extension": False}
    _write(output / "openings.json", make_openings(common, set(exclusion["families"])))
    common["openings"] = _bound(root, (output / "openings.json").relative_to(root).as_posix())
    report = {**common, "schema": "jungle-relation-width-match-preparation-v1", "passed": True,
              "models_bound": len(players), "new_trajectories": 18, "baseline_trajectories": 18,
              "sources": sources, "seconds": time.perf_counter() - started, "teacher_calls": 0,
              "label_files_read": 0, "code_sha256": identity(root, protocol)["code_sha256"]}
    _write(output / "prepared.json", report)
    common["preparation"] = _bound(root, (output / "prepared.json").relative_to(root).as_posix())
    direct_cfg = {**common, "schema": DIRECT_SCHEMA, "pairs": direct_pairs(), "search": SEARCH,
                  "match_seconds": settings["seconds"], "max_nodes": settings["nodes"],
                  "artifact_bytes": settings["artifact_bytes"], "verification_seconds": 600,
                  "output": study["output"] + "/direct"}
    misty_cfg = {**common, "schema": MISTY_SCHEMA, **{k: native_cfg[k] for k in
                 ("snapshot_commit", "native_binary", "native_provenance", "native_rule_assumptions")},
                 "students": {model_name(m, 512, c): {"model": model_name(m, 512, c),
                    "search": "optimized", "limits": TIMED_SEARCH} for m in MODES for c in CONDITIONS},
                 "tiers": TIERS, "probe_seconds": misty_settings["probe_seconds"],
                 "match_seconds": misty_settings["seconds"],
                 "verification_seconds": misty_settings["verification_seconds"],
                 "max_nodes": misty_settings["nodes"], "artifact_bytes": misty_settings["artifact_bytes"],
                 "output": study["output"] + "/misty"}
    for name, cfg in (("direct.json", direct_cfg), ("misty.json", misty_cfg)):
        validate_protocol(cfg); _write(output / name, cfg)
    return report


def direct(root, protocol):
    root = Path(root); protocol = root / protocol if not Path(protocol).is_absolute() else Path(protocol)
    cfg = committed_config(root, protocol); validate_protocol(cfg)
    if cfg["schema"] != DIRECT_SCHEMA:
        raise ValueError("require direct width match protocol")
    base = root / cfg["output"]; base.mkdir(parents=True, exist_ok=False)
    names = {n for pair in cfg["pairs"] for n in pair}
    models, portable = load_width_models(root, cfg, sorted(names))
    # Portable evaluators expose a side-to-move utility callable for legacy audits.
    audit_models = {n: (lambda p, cpu=cpu: (lambda v: v[0] - v[1])(
        cpu.predict(observation(p, check_terminal=False)))) for n, cpu in portable.items()}
    openings = load_width_openings(root, cfg); _write(base / "openings.json", openings)
    ident = identity(root, protocol); started = time.perf_counter(); deadline = started + cfg["match_seconds"]
    games = []; audits = []; nodes = 0; stop = None
    for assignment in inventory(cfg):
        if time.perf_counter() + 30 >= deadline or nodes >= cfg["max_nodes"] or (base / "STOP").exists():
            stop = "batch_budget_or_external_stop"; break
        opening = openings["games"][assignment["opening_index"]]["log"]
        path = base / (assignment["id"] + ".json")
        saved, used = play_game(opening, assignment, models, cfg["search"], deadline - 20,
                                cfg["max_nodes"] - nodes, lambda partial: _write(path, partial))
        nodes += used; _write(path, saved)
        audited = audit_game(saved, opening, assignment, cfg["search"], audit_models, deadline)
        receipt = {"identity": ident, "game_sha256": sha256_file(path), "verification": audited}
        _write(base / (assignment["id"] + "-audit.json"), receipt); audits.append(receipt)
        games.append({**assignment, **game_metrics(saved), "path": path.relative_to(root).as_posix(),
                      "sha256": sha256_file(path)})
        _write(base / "progress.json", {"games": games, "nodes": nodes, "seconds": time.perf_counter() - started})
        print(json.dumps({"finished_game": assignment["id"], "games": len(games),
                          "complete": saved["complete"], "result": saved["log"]["result"]}), flush=True)
        if not saved["complete"]:
            stop = saved["stop_reason"]; break
        if sum(p.stat().st_size for p in base.rglob("*") if p.is_file()) > cfg["artifact_bytes"]:
            stop = "artifact_budget"; break
    report = {**ident, "schema": "jungle-relation-width-direct-result-v1", "protocol": cfg,
              "complete": len(games) == 36 and all(g["complete"] for g in games),
              "expected_games": 36, "games": games, "summary": summarize(games, cfg["pairs"]),
              "nodes": nodes, "seconds": time.perf_counter() - started, "stop_reason": stop,
              "audits": audits, "openings_sha256": sha256_file(base / "openings.json"),
              "teacher_calls": 0, "training_steps": 0}
    _write(base / "result.json", report); return report


def _csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def _model_rows(root, cfg, names):
    rows = []
    for bound in (cfg["training_result"], cfg["baseline_result"]):
        result = json.loads(_binding(root, bound).read_text())
        for t in result["trials"]:
            if t["mode"] not in MODES:
                continue
            name = model_name(t["mode"], t["spec"]["hidden"], t["data_condition"], t["seed"])
            if name in names:
                rows.append({"model": name, "mode": t["mode"], "hidden": t["spec"]["hidden"],
                    "condition": t["data_condition"], "seed": t["seed"], "parameters": t["parameters"],
                    "selected_step": t["selected_step"], "dev_ce": t["scores"]["dev"]["metrics"]["teacher_cross_entropy"],
                    "training_seconds": t["elapsed_seconds"], "model_sha256": t["sha256"]})
    return rows


def analyze_direct(root, protocol):
    root = Path(root); protocol = root / protocol if not Path(protocol).is_absolute() else Path(protocol)
    cfg = committed_config(root, protocol); validate_protocol(cfg); _prepared(root, cfg)
    base = root / cfg["output"]; target = base / "analysis.json"
    if target.exists():
        raise ValueError("preserve previous width direct analysis")
    result = json.loads((base / "result.json").read_text()); expected = inventory(cfg)
    if (result["protocol"] != cfg or result["protocol_sha256"] != sha256_file(protocol)
            or len(result["audits"]) != len(result["games"])
            or result["openings_sha256"] != sha256_file(base / "openings.json")
            or load_width_openings(root, cfg) != json.loads((base / "openings.json").read_text())):
        raise ValueError("direct width result identity differs")
    rows = []; nodes = 0; maximum = 0.; counts = {}
    for i, (item, audit) in enumerate(zip(result["games"], result["audits"])):
        path = _binding(root, item); saved = json.loads(path.read_text())
        if (any(item[k] != expected[i][k] for k in expected[i])
                or audit["game_sha256"] != item["sha256"]
                or audit["identity"]["code_sha256"] != result["code_sha256"]
                or audit["identity"]["protocol_sha256"] != result["protocol_sha256"]
                or any(item[k] != v for k, v in game_metrics(saved).items())):
            raise ValueError("direct width saved game/audit differs")
        nodes += item["nodes"]; maximum = max(maximum, audit["verification"]["maximum_score_error"])
        for k, v in audit["verification"]["checks"].items():
            counts[k] = counts.get(k, 0) + v
        rows.append({"id": item["id"], "first": item["pair"][0], "second": item["pair"][1],
                     "opening": item["opening_index"], "swap": item["swap"], "complete": item["complete"],
                     "winner": item["result"]["winner"] if item["complete"] else None,
                     "reason": item["result"]["reason"] if item["complete"] else None,
                     "turns": item["turns"], "nodes": item["nodes"], "sha256": item["sha256"]})
    summary = summarize(result["games"], cfg["pairs"])
    if (summary != result["summary"] or nodes != result["nodes"] or maximum > 1e-5
            or result["complete"] != (len(rows) == 36 and all(r["complete"] for r in rows))
            or nodes > cfg["max_nodes"] or result["seconds"] > cfg["match_seconds"] + 2):
        raise ValueError("direct width saved aggregate or resource differs")
    models = _model_rows(root, cfg, {n for p in cfg["pairs"] for n in p})
    report = {"schema": "jungle-relation-width-direct-analysis-v1", "verified_saved_records": True,
              "record_date": cfg["record_date"], "complete": result["complete"],
              "result_sha256": sha256_file(base / "result.json"), "games": len(rows),
              "summary": summary, "models": models, "checks": counts, "maximum_score_error": maximum,
              "nodes": nodes, "seconds": result["seconds"],
              "scope": "Two new openings with colors swapped; seed1729; common complete two-ply search; descriptive only."}
    _write(target, report); _csv(base / "models.csv", models)
    if rows:
        _csv(base / "games.csv", rows)
    return report


def analyze_misty(root, protocol):
    root = Path(root); protocol = root / protocol if not Path(protocol).is_absolute() else Path(protocol)
    cfg = committed_config(root, protocol); validate_protocol(cfg); _prepared(root, cfg)
    base = root / cfg["output"]; target = base / "analysis.json"
    if target.exists():
        raise ValueError("preserve previous width Misty analysis")
    result_path = base / "matches.json"; check_path = base / "verification.json"
    result = json.loads(result_path.read_text()); checked = json.loads(check_path.read_text())
    if (result["protocol"] != cfg or result["protocol_sha256"] != sha256_file(protocol)
            or not checked["verified_saved_records"] or checked["result_sha256"] != sha256_file(result_path)
            or checked["complete"] != result["complete"]
            or load_width_openings(root, cfg) != json.loads((base / "openings.json").read_text())):
        raise ValueError("require verified frozen width Misty result")
    def score(g):
        if not g["complete"]:
            return None
        winner = g["result"]["winner"]
        return .5 if not winner else float((g["black"] if winner == 1 else g["white"]) == g["student"])
    def group(games):
        values = [score(g) for g in games if g["complete"]]
        return {"games": len(values), "wins": values.count(1.), "draws": values.count(.5),
                "losses": values.count(0.), "score_fraction": statistics.mean(values) if values else None}
    groups = {n: {"overall": group([g for g in result["games"] if g["student"] == n]),
                  "tiers": {t: group([g for g in result["games"] if g["student"] == n and g["tier"] == t])
                            for t in cfg["tiers"]}} for n in cfg["students"]}
    for n, cells in groups.items():
        for t, cell in cells["tiers"].items():
            if any(v != result["summary"][n + " / " + t][k] for k, v in cell.items()):
                raise ValueError("width Misty independent score aggregation differs")
    paired = {}; index = {(g["student"], g["tier"], g["opening_index"], g["swap"]): g for g in result["games"]}
    for c in CONDITIONS:
        a, b = model_name("terrain", 512, c), model_name("dedup", 512, c); comparisons = []
        for tier in cfg["tiers"]:
            for opening in range(2):
                for swap in range(2):
                    first = index.get((a, tier, opening, swap)); second = index.get((b, tier, opening, swap))
                    if first and second and first["complete"] and second["complete"]:
                        comparisons.append({"tier": tier, "opening": opening, "swap": swap,
                            "first_game": first["id"], "second_game": second["id"],
                            "score_delta": score(first) - score(second)})
        delta = [r["score_delta"] for r in comparisons]
        paired[c] = {"first": a, "second": b, "comparisons": len(delta),
                     "improved": sum(d > 0 for d in delta), "same": delta.count(0.),
                     "worse": sum(d < 0 for d in delta),
                     "mean_score_delta": statistics.mean(delta) if delta else None, "rows": comparisons}
    models = [{**r, **groups[r["model"]]["overall"]} for r in _model_rows(root, cfg, cfg["students"])]
    rows = [{**{k: g[k] for k in ("id", "student", "tier", "opening_index", "swap", "complete", "turns", "sha256")},
             "score": score(g), "reason": g["result"]["reason"] if g["complete"] else None} for g in result["games"]]
    report = {"schema": "jungle-misty-relation-width-analysis-v1", "record_date": cfg["record_date"],
              "complete": result["complete"], "result_sha256": sha256_file(result_path),
              "verification_sha256": sha256_file(check_path), "groups": groups, "paired": paired,
              "models": models, "search_stats": checked["stats"], "played_moves": checked["played_moves"],
              "student_pv_plies": checked["student_pv_plies"], "nodes": result["nodes"],
              "match_seconds": result["seconds"], "verification_seconds": checked["seconds"],
              "scope": "Two shared new openings; 1s students versus unchanged Misty tiers; seed1729; descriptive only, no equal-compute/human/Elo claim."}
    _write(target, report); _csv(base / "models.csv", models)
    if rows:
        _csv(base / "games.csv", rows)
    return report
