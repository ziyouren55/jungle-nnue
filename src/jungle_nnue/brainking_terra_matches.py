"""Frozen BrainKing Terra selections, fresh openings and matched game evidence."""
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
from .relation_width_matches import verified_training, _bound, _csv, SEARCH, TIMED_SEARCH, REFEREE
from .restart_matches import _binding, _family, _write, make_openings, inventory, summarize

STUDY_SCHEMA = "jungle-brainking-terra-study-v1"
TRAINING_SCHEMA = "jungle-brainking-terra-training-result-v1"
VERIFICATION_SCHEMA = "jungle-brainking-terra-verification-v1"
DIRECT_SCHEMA = "jungle-brainking-terra-matches-v1"
MISTY_SCHEMA = "jungle-misty-brainking-terra-v1"
CONDITIONS = ("B50", "B50C100")
HIDDEN = (128, 512)
SEEDS = (1729, 1730, 1731)
COMMON_KEYS = ("training_protocol", "training_result", "training_verification", "baselines",
               "data_manifest", "opening_exclusion", "players", "forbidden", "openings",
               "opening_seed", "opening_count", "opening_plies")


def model_name(hidden, condition, seed=1729):
    return f"PT-Terra-H{hidden}-{condition}-seed{seed}"


def brainking_players(result):
    expected = {(h, c, s) for h in HIDDEN for c in CONDITIONS for s in SEEDS}
    trials = result["trials"]
    if (result["schema"] != TRAINING_SCHEMA or len(trials) != 12
            or {(t["spec"]["hidden"], t["data_condition"], t["seed"]) for t in trials} != expected):
        raise ValueError("require all twelve unique frozen BrainKing trajectories")
    players = {}
    for t in trials:
        hidden, condition, seed = t["spec"]["hidden"], t["data_condition"], t["seed"]
        spec = {"hidden": hidden, "mode": "terrain", "mirror": True}
        binding = {"protocol_sha256": result["protocol_sha256"], "mode": "terrain",
                   "hidden": hidden, "condition": condition, "seed": seed, "step": t["selected_step"]}
        if (t["mode"] != "terrain" or t["spec"] != spec or t["binding"] != binding
                or t.get("hidden", hidden) != hidden or t["optimization_steps"] != 24576):
            raise ValueError("BrainKing selection width, recipe, step or training budget differs")
        players[model_name(hidden, condition, seed)] = {
            **{k: t[k] for k in ("path", "sha256", "binding")},
            "spec": {"kind": "relation-v3", **spec}, "state_sha256": t["selected_sha256"]}
    return players


def verified_brainking(root, result_bound, receipt_bound):
    result = json.loads(_binding(root, result_bound).read_text())
    receipt = json.loads(_binding(root, receipt_bound).read_text())
    players = brainking_players(result)
    if (receipt.get("schema") != VERIFICATION_SCHEMA or not receipt.get("passed")
            or receipt.get("trajectories") != 12
            or receipt.get("training_result_sha256") != result_bound["sha256"]
            or result.get("git_dirty") or result.get("confirmation_opened")
            or result.get("new_teacher_calls", 0) != 0):
        raise ValueError("require matching verified frozen BrainKing training")
    return result, players


def _all_selections(root, cfg):
    new, players = verified_brainking(root, cfg["training_result"], cfg["training_verification"])
    results = [new]
    if set(cfg["baselines"]) != {"128", "512"}:
        raise ValueError("require both frozen C100 width baselines")
    for hidden in HIDDEN:
        bound = cfg["baselines"][str(hidden)]
        old, old_players = verified_training(root, bound["result"], bound["verification"], hidden)
        wanted = {model_name(hidden, "C100", seed) for seed in SEEDS}
        players.update({name: old_players[name] for name in wanted}); results.append(old)
    return new, players, results


def direct_pairs():
    return ([[model_name(512, c), model_name(128, c)] for c in CONDITIONS]
            + [[model_name(h, "B50C100"), model_name(h, "B50")] for h in HIDDEN]
            + [[model_name(h, c), model_name(h, "C100")] for h in HIDDEN for c in CONDITIONS])


def student_names():
    return {model_name(h, c) for h in HIDDEN for c in (*CONDITIONS, "C100")}


def validate_protocol(cfg):
    if (cfg.get("schema") not in (DIRECT_SCHEMA, MISTY_SCHEMA)
            or cfg["opening_seed"] != 73151280 or cfg["opening_count"] != 2
            or cfg["opening_plies"] != 16 or cfg["referee"] != REFEREE
            or cfg["noise"] != 0 or cfg["seed"] != 1729 or cfg["den_extension"] is not False):
        raise ValueError("unexpected frozen BrainKing opening, seed or rule contract")
    if cfg["schema"] == DIRECT_SCHEMA:
        if (cfg["pairs"] != direct_pairs() or cfg["search"] != SEARCH
                or cfg["match_seconds"] != 1800 or cfg["max_nodes"] != 30000000
                or cfg["artifact_bytes"] != 150000000 or cfg["verification_seconds"] != 600):
            raise ValueError("unexpected BrainKing common-depth inventory or fixed budget")
    elif (set(cfg["students"]) != student_names() or cfg["tiers"] != TIERS
            or any(v != {"model": k, "search": "optimized", "limits": TIMED_SEARCH}
                   for k, v in cfg["students"].items())
            or cfg["match_seconds"] != 10800 or cfg["max_nodes"] != 6000000000
            or cfg["artifact_bytes"] != 500000000 or cfg["probe_seconds"] != 120
            or cfg["verification_seconds"] != 600):
        raise ValueError("unexpected one-second BrainKing Misty inventory or fixed budget")


def _prepared(root, cfg):
    report = json.loads(_binding(root, cfg["preparation"]).read_text())
    study = json.loads(_binding(root, cfg["training_protocol"]).read_text())
    manifest = json.loads(_binding(root, cfg["data_manifest"]).read_text())
    if (report["schema"] != "jungle-brainking-terra-match-preparation-v1" or not report["passed"]
            or any(cfg[k] != report[k] for k in COMMON_KEYS)
            or study["schema"] != STUDY_SCHEMA or study["baselines"] != cfg["baselines"]
            or study["data_manifest"] != cfg["data_manifest"]
            or manifest["opening_exclusion"] != cfg["opening_exclusion"]
            or cfg["training_result"]["path"] != study["output"] + "/training/result.json"
            or cfg["training_verification"]["path"] != study["output"] + "/verification.json"):
        raise ValueError("BrainKing match preparation or training/data identity differs")
    current = {p.relative_to(root).as_posix(): sha256_file(p)
               for p in (root / "src/jungle_nnue").rglob("*.py")}
    if report["code_sha256"] != current:
        raise ValueError("BrainKing match code changed since preparation")
    return report


def load_brainking_models(root, cfg, names=None):
    from .pikafish_transfer.relation_evaluator import RelationFastEvaluator
    from .pikafish_transfer.relation_model import RelationCPU
    _prepared(root, cfg); new, players, _ = _all_selections(root, cfg)
    if players != cfg["players"] or new["protocol_sha256"] != cfg["training_protocol"]["sha256"]:
        raise ValueError("BrainKing match players differ from verified frozen selections")
    core = [*sorted((root / "src/jungle_nnue/pikafish_transfer").glob("*.py")),
            *[root / "src/jungle_nnue/engine" / p for p in
              ("rules.py", "context.py", "search.py", "optimized_search.py")]]
    if any(new["code_sha256"].get(p.relative_to(root).as_posix()) != sha256_file(p) for p in core):
        raise ValueError("model, rule or search core differs from BrainKing training")
    evaluators = {}; portable = {}
    for name in sorted(cfg["students"] if names is None else names):
        item = players[name]; document = json.loads(_binding(root, item).read_text())
        evaluators[name] = RelationFastEvaluator(document, item["spec"], item["binding"])
        portable[name] = RelationCPU(document)
    return evaluators, portable


def load_brainking_openings(root, cfg):
    _prepared(root, cfg)
    forbidden = json.loads(_binding(root, cfg["forbidden"]).read_text())
    openings = json.loads(_binding(root, cfg["openings"]).read_text())
    if (forbidden["schema"] != "jungle-misty-scale-opening-exclusion-v1"
            or forbidden["public_prefix_plies"] != 8 or forbidden["confirmation_opened"]
            or openings != make_openings(cfg, set(forbidden["families"]))):
        raise ValueError("frozen BrainKing opening recipe or exclusion differs")
    return openings


def extend_exclusions(root, base_bound, sources):
    """Extend prepared full-history board families without reading labels or scores."""
    base = json.loads(_binding(root, base_bound).read_text())
    if (base["schema"] != "jungle-misty-scale-opening-exclusion-v1"
            or base["public_prefix_plies"] != 8 or base["confirmation_opened"]):
        raise ValueError("BrainKing full-history opening exclusion contract differs")
    families = set(base["families"]); inputs = []; states = 0
    for source in sources:
        result = json.loads(_binding(root, source["result"]).read_text())
        receipt = json.loads(_binding(root, source["verification"]).read_text())
        expected = 36 if source["kind"] == "direct" else 96
        result_schema = ("jungle-relation-width-direct-result-v1" if source["kind"] == "direct"
                         else "jungle-misty-ladder-matches-v1")
        receipt_schema = ("jungle-relation-width-direct-analysis-v1" if source["kind"] == "direct"
                          else "jungle-misty-ladder-verification-v1")
        if (source["kind"] not in ("direct", "misty") or result["schema"] != result_schema
                or receipt["schema"] != receipt_schema or not result["complete"]
                or not receipt["complete"] or not receipt["verified_saved_records"]
                or receipt["result_sha256"] != source["result"]["sha256"]
                or receipt["games"] != expected or len(result["games"]) != expected):
            raise ValueError("require verified complete prior width game evidence")
        for item in result["games"]:
            record = json.loads(_binding(root, item).read_text())
            if not item["complete"] or not record["complete"]:
                raise ValueError("unfinished prior width exclusion game")
            positions = Game.replay(record["log"]).positions[9:]
            families.update(_family(p) for p in positions); states += len(positions)
            inputs.append({"path": item["path"], "sha256": item["sha256"]})
    return {"schema": "jungle-misty-scale-opening-exclusion-v1", "base": base_bound,
            "sources": sources, "source_inputs": inputs, "families": sorted(families),
            "base_family_count": len(base["families"]), "additional_games_read": len(inputs),
            "additional_nonpublic_states_read": states, "public_prefix_plies": 8,
            "teacher_calls": 0, "confirmation_opened": False, "label_files_read": 0}


def prepare(root, protocol):
    root = Path(root); protocol = root / protocol if not Path(protocol).is_absolute() else Path(protocol)
    study = committed_config(root, protocol)
    if study["schema"] != STUDY_SCHEMA:
        raise ValueError("unexpected BrainKing study preparation protocol")
    output = root / study["output"] / "preparation"
    if output.exists():
        raise ValueError("preserve previous BrainKing match preparation")
    started = time.perf_counter(); manifest = json.loads(_binding(root, study["data_manifest"]).read_text())
    cfg = {"record_date": study["record_date"], "training_protocol": _bound(root, protocol.relative_to(root).as_posix()),
           "training_result": _bound(root, study["output"] + "/training/result.json"),
           "training_verification": _bound(root, study["output"] + "/verification.json"),
           "baselines": study["baselines"], "data_manifest": study["data_manifest"],
           "opening_exclusion": manifest["opening_exclusion"],
           "opening_seed": 73151280, "opening_count": 2, "opening_plies": 16,
           "referee": REFEREE, "noise": 0, "seed": 1729, "den_extension": False}
    new, cfg["players"], results = _all_selections(root, cfg)
    if new["protocol_sha256"] != cfg["training_protocol"]["sha256"]:
        raise ValueError("BrainKing training protocol binding differs")
    chosen = {p["path"] for p in cfg["players"].values()}
    for result in results:
        for t in result["trials"]:
            if t["path"] in chosen:
                _binding(root, t)
                for kind in ("checkpoint", "curve"):
                    _binding(root, {"path": t[kind + "_path"], "sha256": t[kind + "_sha256"]})
    sources = [{"kind": "direct",
                "result": _bound(root, "artifacts/runs/pt-relation-width/v1/direct/result.json"),
                "verification": _bound(root, "docs/experiments/pt-relation-width/direct-analysis.json")},
               {"kind": "misty",
                "result": _bound(root, "docs/experiments/pt-relation-width/misty-matches.json"),
                "verification": _bound(root, "docs/experiments/pt-relation-width/misty-verification.json")}]
    excluded = extend_exclusions(root, cfg["opening_exclusion"], sources)
    excluded.update(record_date=study["record_date"], preparer_sha256=sha256_file(Path(__file__)))
    openings = make_openings(cfg, set(excluded["families"]))
    native_cfg = json.loads((root / "configs/experiments/pt-relation-width-misty-v1.json").read_text())
    output.mkdir(parents=True)
    _write(output / "opening-exclusion.json", excluded); _write(output / "openings.json", openings)
    cfg["forbidden"] = _bound(root, (output / "opening-exclusion.json").relative_to(root).as_posix())
    cfg["openings"] = _bound(root, (output / "openings.json").relative_to(root).as_posix())
    report = {**cfg, "schema": "jungle-brainking-terra-match-preparation-v1", "passed": True,
              "models_bound": 18, "new_trajectories": 12, "baseline_trajectories": 6,
              "sources": sources, "native_protocol": _bound(root, "configs/experiments/pt-relation-width-misty-v1.json"),
              "seconds": time.perf_counter() - started, "teacher_calls": 0, "label_files_read": 0,
              "code_sha256": identity(root, protocol)["code_sha256"]}
    _write(output / "prepared.json", report)
    cfg["preparation"] = _bound(root, (output / "prepared.json").relative_to(root).as_posix())
    direct_cfg = {**cfg, "schema": DIRECT_SCHEMA, "pairs": direct_pairs(), "search": SEARCH,
                  "match_seconds": 1800, "max_nodes": 30000000, "artifact_bytes": 150000000,
                  "verification_seconds": 600, "output": study["output"] + "/direct"}
    misty_cfg = {**cfg, "schema": MISTY_SCHEMA, **{k: native_cfg[k] for k in
                 ("snapshot_commit", "native_binary", "native_provenance", "native_rule_assumptions")},
                 "students": {n: {"model": n, "search": "optimized", "limits": TIMED_SEARCH}
                              for n in sorted(student_names())}, "tiers": TIERS,
                 "probe_seconds": 120, "match_seconds": 10800, "verification_seconds": 600,
                 "max_nodes": 6000000000, "artifact_bytes": 500000000, "output": study["output"] + "/misty"}
    for name, match in (("direct.json", direct_cfg), ("misty.json", misty_cfg)):
        validate_protocol(match); _write(output / name, match)
    return report


def direct(root, protocol):
    root = Path(root); protocol = root / protocol if not Path(protocol).is_absolute() else Path(protocol)
    cfg = committed_config(root, protocol); validate_protocol(cfg)
    if cfg["schema"] != DIRECT_SCHEMA:
        raise ValueError("require BrainKing direct match protocol")
    base = root / cfg["output"]
    if base.exists():
        raise ValueError("preserve previous BrainKing direct matches")
    models, portable = load_brainking_models(root, cfg, student_names())
    audit_models = {n: (lambda p, cpu=cpu: (lambda v: v[0] - v[1])(
        cpu.predict(observation(p, check_terminal=False)))) for n, cpu in portable.items()}
    openings = load_brainking_openings(root, cfg); base.mkdir(parents=True); _write(base / "openings.json", openings)
    ident = identity(root, protocol); started = time.perf_counter(); deadline = started + cfg["match_seconds"]
    games = []; audits = []; nodes = 0; stop = None
    for assignment in inventory(cfg):
        if time.perf_counter() + 30 >= deadline or nodes >= cfg["max_nodes"] or (base / "STOP").exists():
            stop = "batch_budget_or_external_stop"; break
        opening = openings["games"][assignment["opening_index"]]["log"]; path = base / (assignment["id"] + ".json")
        saved, used = play_game(opening, assignment, models, cfg["search"], deadline - 20,
                                cfg["max_nodes"] - nodes, lambda partial: _write(path, partial))
        nodes += used; _write(path, saved)
        verified = audit_game(saved, opening, assignment, cfg["search"], audit_models, deadline)
        receipt = {"identity": ident, "game_sha256": sha256_file(path), "verification": verified}
        audit_path = base / (assignment["id"] + "-audit.json"); _write(audit_path, receipt)
        audits.append({"path": audit_path.relative_to(root).as_posix(), "sha256": sha256_file(audit_path)})
        games.append({**assignment, **game_metrics(saved), "path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)})
        _write(base / "progress.json", {"games": games, "nodes": nodes, "seconds": time.perf_counter() - started})
        print(json.dumps({"finished_game": assignment["id"], "games": len(games),
                          "complete": saved["complete"], "result": saved["log"]["result"]}), flush=True)
        if not saved["complete"]:
            stop = saved["stop_reason"]; break
        if sum(p.stat().st_size for p in base.rglob("*") if p.is_file()) > cfg["artifact_bytes"]:
            stop = "artifact_budget"; break
    result = {**ident, "schema": "jungle-brainking-terra-direct-result-v1", "protocol": cfg,
              "complete": len(games) == 32 and all(g["complete"] for g in games), "expected_games": 32,
              "games": games, "summary": summarize(games, cfg["pairs"]), "nodes": nodes,
              "seconds": time.perf_counter() - started, "stop_reason": stop, "audits": audits,
              "openings_sha256": sha256_file(base / "openings.json"), "teacher_calls": 0, "training_steps": 0}
    _write(base / "result.json", result); return result


def _model_rows(root, cfg):
    _, _, results = _all_selections(root, cfg); rows = []
    for result in results:
        for t in result["trials"]:
            hidden = t["spec"]["hidden"]
            name = model_name(hidden, t["data_condition"], t["seed"])
            if (t["mode"] != "terrain" or name not in student_names()):
                continue
            rows.append({"model": name, "hidden": hidden, "condition": t["data_condition"],
                         "seed": t["seed"], "parameters": t["parameters"], "selected_step": t["selected_step"],
                         "dev_ce": t["scores"]["dev"]["metrics"]["teacher_cross_entropy"],
                         "training_seconds": t["elapsed_seconds"], "model_sha256": t["sha256"]})
    return rows


def _score(game, player):
    if not game["complete"]:
        return None
    winner = game["result"]["winner"]
    return .5 if not winner else float((game["black"] if winner == 1 else game["white"]) == player)


def _group(games, player):
    values = [_score(g, player) for g in games if g["complete"]]
    return {"games": len(values), "wins": values.count(1.), "draws": values.count(.5),
            "losses": values.count(0.), "score_fraction": statistics.mean(values) if values else None}


def _paired_rows(first, second, rows):
    delta = [r["score_delta"] for r in rows]
    return {"first": first, "second": second, "comparisons": len(rows),
            "improved": sum(d > 0 for d in delta), "same": delta.count(0.), "worse": sum(d < 0 for d in delta),
            "mean_score_delta": statistics.mean(delta) if delta else None, "rows": rows}


def analyze_direct(root, protocol):
    root = Path(root); protocol = root / protocol if not Path(protocol).is_absolute() else Path(protocol)
    cfg = committed_config(root, protocol); validate_protocol(cfg); _prepared(root, cfg)
    base = root / cfg["output"]; target = base / "analysis.json"
    if target.exists():
        raise ValueError("preserve previous BrainKing direct analysis")
    result = json.loads((base / "result.json").read_text()); expected = inventory(cfg)
    if (result["protocol"] != cfg or result["protocol_sha256"] != sha256_file(protocol)
            or len(result["audits"]) != len(result["games"]) or len(result["games"]) > len(expected)
            or result["openings_sha256"] != sha256_file(base / "openings.json")
            or load_brainking_openings(root, cfg) != json.loads((base / "openings.json").read_text())):
        raise ValueError("BrainKing direct result identity differs")
    rows = []; nodes = 0; maximum = 0.; counts = {}; search_stats = {}
    for i, (item, bound) in enumerate(zip(result["games"], result["audits"])):
        saved = json.loads(_binding(root, item).read_text()); receipt = json.loads(_binding(root, bound).read_text())
        if (any(item[k] != expected[i][k] for k in expected[i])
                or receipt["game_sha256"] != item["sha256"]
                or any(receipt["identity"][k] != result[k] for k in ("code_sha256", "protocol_sha256", "git_head"))
                or any(item[k] != v for k, v in game_metrics(saved).items())):
            raise ValueError("BrainKing direct saved game or audit differs")
        nodes += item["nodes"]; maximum = max(maximum, receipt["verification"]["maximum_score_error"])
        for key, value in receipt["verification"]["checks"].items():
            counts[key] = counts.get(key, 0) + value
        for turn in saved["turns"]:
            name = turn["evaluator"]; s = turn["search"]
            bucket = search_stats.setdefault(name, {"moves": 0, "nodes": 0, "seconds": 0., "depths": {}})
            bucket["moves"] += 1; bucket["nodes"] += s["nodes"]; bucket["seconds"] += s["seconds"]
            depth = str(s["completed_depth"]); bucket["depths"][depth] = bucket["depths"].get(depth, 0) + 1
        rows.append({"id": item["id"], "first": item["pair"][0], "second": item["pair"][1],
                     "opening": item["opening_index"], "swap": item["swap"], "complete": item["complete"],
                     "first_score": _score(item, item["pair"][0]), "turns": item["turns"],
                     "reason": item["result"]["reason"] if item["complete"] else None,
                     "nodes": item["nodes"], "sha256": item["sha256"]})
    summary = summarize(result["games"], cfg["pairs"])
    if (summary != result["summary"] or nodes != result["nodes"] or maximum > 1e-5
            or result["complete"] != (len(rows) == 32 and all(r["complete"] for r in rows))
            or nodes > cfg["max_nodes"] or result["seconds"] > cfg["match_seconds"] + 2):
        raise ValueError("BrainKing direct aggregate, coverage or budget differs")
    models = _model_rows(root, cfg)
    groups = {n: _group([g for g in result["games"] if n in g["pair"]], n) for n in student_names()}
    paired = {}
    index = {(tuple(g["pair"]), g["opening_index"], g["swap"]): g for g in result["games"]}
    for hidden in HIDDEN:
        first, second, opponent = model_name(hidden, "B50C100"), model_name(hidden, "B50"), model_name(hidden, "C100")
        comparisons = []
        for opening in range(2):
            for swap in range(2):
                a = index.get(((first, opponent), opening, swap)); b = index.get(((second, opponent), opening, swap))
                if a and b and a["complete"] and b["complete"]:
                    comparisons.append({"opening": opening, "swap": swap, "first_game": a["id"],
                                        "second_game": b["id"], "opponent": opponent,
                                        "score_delta": _score(a, first) - _score(b, second)})
        paired[first + " minus " + second + " against " + opponent] = _paired_rows(first, second, comparisons)
    report = {"schema": "jungle-brainking-terra-direct-analysis-v1", "verified_saved_records": True,
              "record_date": cfg["record_date"], "complete": result["complete"], "games": len(rows),
              "result_sha256": sha256_file(base / "result.json"), "summary": summary, "models": models,
              "groups": groups, "paired": paired,
              "search_stats": search_stats, "checks": counts, "maximum_score_error": maximum,
              "nodes": nodes, "seconds": result["seconds"],
              "scope": "Two fresh shared openings, colors swapped; fixed seed1729; complete two-ply search; descriptive only."}
    _write(target, report); _csv(base / "models.csv", models)
    if rows:
        _csv(base / "games.csv", rows)
    return report


def paired_misty(games, tiers):
    index = {(g["student"], g["tier"], g["opening_index"], g["swap"]): g for g in games}
    if len(index) != len(games):
        raise ValueError("duplicate BrainKing Misty assignment")
    paired = {}
    comparisons = direct_pairs() + [[model_name(512, "C100"), model_name(128, "C100")]]
    for first, second in comparisons:
        rows = []
        for tier in tiers:
            for opening in range(2):
                for swap in range(2):
                    a = index.get((first, tier, opening, swap)); b = index.get((second, tier, opening, swap))
                    if a and b and a["complete"] and b["complete"]:
                        rows.append({"tier": tier, "opening": opening, "swap": swap,
                                     "first_game": a["id"], "second_game": b["id"],
                                     "score_delta": _score(a, first) - _score(b, second)})
        paired[first + " minus " + second] = _paired_rows(first, second, rows)
    return paired


def analyze_misty(root, protocol):
    root = Path(root); protocol = root / protocol if not Path(protocol).is_absolute() else Path(protocol)
    cfg = committed_config(root, protocol); validate_protocol(cfg); _prepared(root, cfg)
    base = root / cfg["output"]; target = base / "analysis.json"
    if target.exists():
        raise ValueError("preserve previous BrainKing Misty analysis")
    result_path = base / "matches.json"; receipt_path = base / "verification.json"
    result = json.loads(result_path.read_text()); receipt = json.loads(receipt_path.read_text())
    if (result["protocol"] != cfg or result["protocol_sha256"] != sha256_file(protocol)
            or receipt["schema"] != "jungle-misty-ladder-verification-v1" or not receipt["verified_saved_records"]
            or receipt["result_sha256"] != sha256_file(result_path) or receipt["complete"] != result["complete"]
            or receipt["games"] != sum(g["complete"] for g in result["games"])
            or load_brainking_openings(root, cfg) != json.loads((base / "openings.json").read_text())):
        raise ValueError("require verified frozen BrainKing Misty result")
    groups = {n: {"overall": _group([g for g in result["games"] if g["student"] == n], n),
                  "tiers": {t: _group([g for g in result["games"] if g["student"] == n and g["tier"] == t], n)
                            for t in cfg["tiers"]}} for n in cfg["students"]}
    for name, cells in groups.items():
        for tier, cell in cells["tiers"].items():
            if any(v != result["summary"][name + " / " + tier][k] for k, v in cell.items()):
                raise ValueError("BrainKing Misty independent score aggregation differs")
    for game in result["games"]:
        _binding(root, game)
    models = [{**r, **groups[r["model"]]["overall"]} for r in _model_rows(root, cfg)]
    rows = [{**{k: g[k] for k in ("id", "student", "tier", "opening_index", "swap", "complete", "turns", "sha256")},
             "score": _score(g, g["student"]), "reason": g["result"]["reason"] if g["complete"] else None}
            for g in result["games"]]
    report = {"schema": "jungle-misty-brainking-terra-analysis-v1", "record_date": cfg["record_date"],
              "complete": result["complete"], "result_sha256": sha256_file(result_path),
              "verification_sha256": sha256_file(receipt_path), "groups": groups,
              "paired": paired_misty(result["games"], cfg["tiers"]), "models": models,
              "search_stats": receipt["stats"], "played_moves": receipt["played_moves"],
              "student_pv_plies": receipt["student_pv_plies"], "nodes": result["nodes"],
              "match_seconds": result["seconds"], "verification_seconds": receipt["seconds"],
              "scope": "Six frozen new/old students share two fresh openings and 1s; Misty tiers unchanged; seed1729; descriptive, no human/Elo/equal-compute claim."}
    _write(target, report); _csv(base / "models.csv", models)
    if rows:
        _csv(base / "games.csv", rows)
    return report
