"""Frozen Terra width/source-mixture study on imported BrainKing teacher labels."""

from collections import defaultdict
import copy
import csv
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .capacity_restart_training import align_padding
from .data.development import sha256_file
from .data.supervision_study import committed_config, group_mass
from .engine.teacher import write_json
from .large_data_training import CHECKPOINTS, load as load_old, slim_rows, slice_tensors
from .leaf_transfer_training import measure, _save_predictions, _portable_indices
from .method_transfer import decision_sets
from .pikafish_transfer import relations_v3 as features
from .pikafish_transfer.relation_model import RelationNetwork, RelationCPU, tensors, export_model
from .relation_study import metadata, probabilities
from .relation_study_evaluation import predictions, independent_metrics
from .relation_width_matches import verified_training
from .restart_training import compact
from .supervision_training import digest_state

SCHEMA = "jungle-brainking-terra-study-v1"
TRAINING_SCHEMA = "jungle-brainking-terra-training-result-v1"
VERIFICATION_SCHEMA = "jungle-brainking-terra-verification-v1"
WIDTHS = [128, 512]
CONDITIONS = ["B50", "B50C100"]
SEEDS = [1729, 1730, 1731]
MIXTURES = {"B50": {"natural": 16, "brainking": 48},
            "B50C100": {"natural": 16, "brainking": 32, "restart": 16}}
TRAINING = {"steps": 24576, "optimizer": "Adam", "learning_rate": .001,
            "batch_size": 64, "threads": 2,
            "selection": "earliest strict minimum common dev component-equal KL",
            "mixed_batches": MIXTURES}
METRICS = ("teacher_cross_entropy", "teacher_entropy", "teacher_kl", "utility_mse")


def validate_protocol(cfg):
    if (cfg.get("schema") != SCHEMA or cfg.get("widths") != WIDTHS
            or any(type(x) is not int for x in cfg.get("widths", []))
            or cfg.get("modes", ["terrain"]) != ["terrain"]
            or cfg.get("conditions") != CONDITIONS or cfg.get("seeds") != SEEDS
            or cfg.get("checkpoints") != CHECKPOINTS or cfg.get("training") != TRAINING
            or cfg.get("output") != "artifacts/runs/brainking-terra/v1"):
        raise ValueError("frozen BrainKing Terra study contract differs")
    limits = cfg.get("limits", {})
    if (not 0 < limits.get("seconds", 0) <= 7200
            or not 0 < limits.get("artifact_bytes", 0) <= 2000000000
            or not 0 < cfg.get("verification_seconds", 0) <= 900
            or set(cfg.get("baselines", {})) != {"128", "512"}):
        raise ValueError("BrainKing Terra resource or baseline contract differs")
    return cfg


def config(root, protocol):
    return validate_protocol(committed_config(Path(root), Path(root) / protocol))


def _bound_json(root, item):
    path = root / item["path"]
    if sha256_file(path) != item["sha256"]:
        raise ValueError("bound metadata changed: " + item["path"])
    return json.loads(path.read_text())


def load(root, cfg):
    """Consume only the importer's explicitly isolated train rows and old dev."""
    manifest = _bound_json(root, cfg["data_manifest"])
    if (manifest.get("schema") != "jungle-brainking-label-import-v1"
            or manifest.get("ready_for_exploratory_training") is not True
            or manifest.get("splits", {}).get("brainking") != cfg["inputs"]["brainking"]):
        raise ValueError("BrainKing source-preserving import gate failed")
    _bound_json(root, manifest["opening_exclusion"])
    rows, _, audit = load_old(root, cfg)
    rows["brainking"] = slim_rows(root, cfg["inputs"]["brainking"])
    if not rows["brainking"]:
        raise ValueError("empty BrainKing train pool")
    dev_ids = {r["id"] for r in rows["dev"]}
    dev_groups = {r["group_id"] for r in rows["dev"]}
    for row in rows["brainking"]:
        q = np.asarray(row.get("target_wld", []), dtype=np.float64)
        if (row.get("schema") != "jungle-observation-wld-v1"
                or row.get("dataset_schema") != "jungle-standard-teacher-row-v1"
                or row.get("split") != "train"
                or not isinstance(row.get("group_id"), str) or not row["group_id"]
                or row["id"] in dev_ids or row["group_id"] in dev_groups
                or q.shape != (3,) or not np.isfinite(q).all() or (q < 0).any()
                or (q > 1).any() or abs(float(q.sum()) - 1) > 1e-6
                or not np.isfinite(row.get("weight", np.nan)) or row["weight"] <= 0):
            raise ValueError("BrainKing train role, identity or target differs")
    return rows, {"old_inputs": audit, "brainking_import": cfg["data_manifest"],
                  "brainking_rows": len(rows["brainking"]),
                  "brainking_components": len({r["group_id"] for r in rows["brainking"]}),
                  "confirmation_opened": False, "new_teacher_calls": 0}


def historical(root, cfg):
    trials = []
    for hidden in WIDTHS:
        bounds = cfg["baselines"][str(hidden)]
        result, _ = verified_training(root, bounds["result"], bounds["verification"], hidden)
        selected = [t for t in result["trials"]
                    if t["mode"] == "terrain" and t["data_condition"] == "C100"]
        if len(selected) != 3 or {t["seed"] for t in selected} != set(SEEDS):
            raise ValueError("old Terra C100 controls are incomplete")
        for source in selected:
            trial = copy.deepcopy(source)
            for field in ("path", "checkpoint_path", "curve_path"):
                if sha256_file(root / trial[field]) != trial[field.replace("path", "sha256")]:
                    raise ValueError("old selected Terra artifact changed")
            trial.update(hidden=hidden, reused=True, source_result=bounds["result"],
                         source_verification=bounds["verification"])
            trials.append(trial)
    return trials


def sample_schedule(rows, condition, seed, steps):
    """Separate component-equal streams; joint BrainKing takes the same draw prefix."""
    if condition not in MIXTURES or type(seed) is not int or type(steps) is not int or steps <= 0:
        raise ValueError("invalid source-mixture sampling identity")
    result = {}
    for domain, width, offset in (("natural", 16, 0), ("brainking", 48, 1000000),
                                  ("restart", 16, 2000000)):
        if domain not in MIXTURES[condition]:
            continue
        current = rows.get(domain)
        if not current or any(not np.isfinite(r.get("weight", np.nan)) or r["weight"] <= 0 for r in current):
            raise ValueError("invalid or empty component-weighted source pool")
        generator = torch.Generator().manual_seed(seed + offset)
        indices = torch.multinomial(torch.tensor(group_mass(current), dtype=torch.float64),
                                    steps * width, replacement=True, generator=generator).reshape(steps, width)
        result[domain] = indices[:, :MIXTURES[condition][domain]].contiguous()
    return result


def exposure(schedules, rows, step):
    result = {}
    for domain, full in schedules.items():
        if type(step) is not int or not 0 <= step <= len(full):
            raise ValueError("exposure prefix is outside the saved update budget")
        indices = full[:step].contiguous()
        unique = torch.unique(indices).tolist()
        result[domain] = {"samples": int(indices.numel()), "unique_rows_seen": len(unique),
                          "components_seen": len({rows[domain][i]["group_id"] for i in unique}),
                          "pool_rows": len(rows[domain]),
                          "pool_components": len({r["group_id"] for r in rows[domain]}),
                          "order_sha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest()}
    return result


def fit(model, data, schedules, checkpoints, observe, deadline):
    if not schedules:
        raise ValueError("missing mixed-source schedule")
    steps = len(next(iter(schedules.values())))
    condition = next((c for c, mixture in MIXTURES.items() if set(mixture) == set(schedules)), None)
    if (condition is None
            or any(v.ndim != 2 or len(v) != steps for v in schedules.values())
            or any(v.shape[1] != MIXTURES[condition][d] for d, v in schedules.items())):
        raise ValueError("mixed batch must contain exactly 64 samples")
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    observe(0)
    for step in range(1, steps + 1):
        if time.perf_counter() >= deadline:
            raise TimeoutError("BrainKing Terra training wall budget exceeded")
        model.train(); optimizer.zero_grad(set_to_none=True)
        sampled = [(data[d], indices[step - 1]) for d, indices in schedules.items()]
        inputs = tuple(torch.cat([value[0][axis][ids] for value, ids in sampled])
                       for axis in range(len(sampled[0][0][0])))
        targets = torch.cat([value[1][ids] for value, ids in sampled])
        # Domain and component mass are already represented by the sample schedule.
        loss = -(targets * model(*inputs).log_softmax(1)).sum(1).mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite mixed-source training loss")
        loss.backward(); optimizer.step()
        if step in checkpoints:
            observe(step)


def source_probe_indices(rows, maximum_components=4096, maximum_rows=8192):
    """Bound curve diagnostics with fixed whole components, never selected by labels."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["group_id"]].append(index)
    ordered = sorted(groups, key=lambda g: hashlib.sha256(("brainking-terra-probe-v1:" + g).encode()).digest())
    chosen = set(); count = 0
    for group in ordered:
        if len(chosen) >= maximum_components:
            break
        if count + len(groups[group]) <= maximum_rows:
            chosen.add(group); count += len(groups[group])
    if not chosen:
        raise ValueError("no whole component fits the declared source-curve probe")
    return [i for i, r in enumerate(rows) if r["group_id"] in chosen]


def _source_rows(rows, condition):
    result = {"natural": rows["natural"], "dev": rows["dev"], "brainking": rows["brainking"]}
    if condition == "B50C100":
        result["restart"] = rows["c100000"]
    return result


def _packed(rows, hidden):
    return align_padding({k: tensors(v, {"hidden": hidden, "mode": "terrain", "mirror": True})
                          for k, v in rows.items() if k in ("natural", "dev", "brainking", "c100000")})


def _bytes(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def reservations(root, cfg, brainking_rows):
    result = {}
    for trial in historical(root, cfg):
        total = _bytes((root / trial["path"]).parent)
        # Includes the full new source predictions plus space for JSON/receipts.
        reserve = int((total + brainking_rows * 180 + 2000000) * 1.25)
        width = str(trial["hidden"])
        result[width] = max(result.get(width, 0), reserve)
    return result


def preflight(root, protocol):
    root = Path(root); cfg = config(root, protocol); ident = metadata(root, root / protocol)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    started = time.perf_counter(); rows, audit = load(root, cfg)
    output = root / cfg["output"] / "preflight"; output.mkdir(parents=True, exist_ok=False)
    reserve = reservations(root, cfg, len(rows["brainking"]))
    timings = {}; parameter_counts = {}
    for hidden in WIDTHS:
        tick = time.perf_counter(); data = _packed(rows, hidden)
        preparation = time.perf_counter() - tick
        current = {"preparation_seconds": preparation, "256_step_seconds": {}}
        for condition in CONDITIONS:
            rs = {k: v[:256] for k, v in _source_rows(rows, condition).items() if k != "dev"}
            dd = {k: slice_tensors(data["c100000" if k == "restart" else k], list(range(len(v))))
                  for k, v in rs.items()}
            schedule = sample_schedule(rs, condition, 1729, 256)
            model = RelationNetwork({"hidden": hidden, "mode": "terrain", "mirror": True}, seed=1729)
            parameter_counts[str(hidden)] = sum(p.numel() for p in model.parameters())
            tick = time.perf_counter()
            fit(model, dd, schedule, [0, 256], lambda _: None, float("inf"))
            current["256_step_seconds"][condition] = time.perf_counter() - tick
            del model, schedule, dd
        timings[str(hidden)] = current
        write_json(output / "progress.json", timings)
        del data; gc.collect()
    estimate = sum(sum(v["256_step_seconds"].values()) * 96 * 3 + v["preparation_seconds"]
                   for v in timings.values())
    storage = sum(reserve.values()) * 6
    report = {"schema": "jungle-brainking-terra-preflight-v1", **ident, "passed": True,
              "widths": timings, "parameters": parameter_counts, "data_audit": audit,
              "vocabulary_sha256": features.table("terrain").sha256,
              "estimated_optimization_seconds": estimate, "estimated_artifact_bytes": storage,
              "per_trajectory_reservation_bytes": reserve, "probe_optimizer_steps": 1024,
              "probe_used_dev_for_selection": False, "confirmation_opened": False,
              "new_teacher_calls": 0, "elapsed_seconds": time.perf_counter() - started}
    if storage > cfg["limits"]["artifact_bytes"]:
        raise ValueError("BrainKing Terra export reservation exceeds storage budget")
    write_json(output / "result.json", report)
    return report


def run(root, protocol):
    root = Path(root); cfg = config(root, protocol); ident = metadata(root, root / protocol)
    base = root / cfg["output"]
    gate = json.loads((base / "preflight/result.json").read_text())
    if (not gate.get("passed") or gate["code_sha256"] != ident["code_sha256"]
            or gate["protocol_sha256"] != ident["protocol_sha256"]):
        raise ValueError("preflight source/protocol binding differs")
    if (gate["estimated_optimization_seconds"] > cfg["limits"]["seconds"] * .8
            or gate["estimated_artifact_bytes"] > cfg["limits"]["artifact_bytes"]):
        raise ValueError("preflight cost rejects the declared trajectory budget")
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    started = time.perf_counter(); deadline = started + cfg["limits"]["seconds"]
    rows, audit = load(root, cfg); old = historical(root, cfg)
    decisions = json.loads((root / cfg["inputs"]["decisions"]["path"]).read_text())
    output = base / "training"; output.mkdir(parents=True, exist_ok=False)
    probes = {k: source_probe_indices(rows[k]) for k in ("brainking", "c100000")}
    write_json(output / "curve-probes.json", {k: [rows[k][i]["id"] for i in indices] for k, indices in probes.items()})
    trials = []
    for hidden in WIDTHS:
        data = _packed(rows, hidden)
        spec = {"hidden": hidden, "mode": "terrain", "mirror": True}
        for seed in SEEDS:
            for condition in CONDITIONS:
                reserve = gate["per_trajectory_reservation_bytes"][str(hidden)]
                if _bytes(output) + reserve > cfg["limits"]["artifact_bytes"]:
                    raise ValueError("insufficient reserved storage for the next trajectory")
                estimate = gate["widths"][str(hidden)]["256_step_seconds"][condition] * 96 + 30
                previous = [t["elapsed_seconds"] for t in trials if t["hidden"] == hidden]
                if time.perf_counter() + max([estimate] + previous) * 1.25 >= deadline:
                    raise TimeoutError("insufficient reserved time for the next trajectory")
                tick = time.perf_counter(); name = f"terrain-H{hidden}-{condition}-seed{seed}"
                folder = output / name; folder.mkdir()
                rs = _source_rows(rows, condition)
                dd = {k: data["c100000" if k == "restart" else k] for k in rs}
                ds = {k: decision_sets(v, decisions) for k, v in rs.items() if k in ("natural", "dev")}
                probe_rows = {k: [rs[k][i] for i in probes["c100000" if k == "restart" else k]]
                              for k in rs if k in ("brainking", "restart")}
                probe_data = {k: slice_tensors(dd[k], probes["c100000" if k == "restart" else k]) for k in probe_rows}
                curve = []; best = None
                model = RelationNetwork(spec, seed=seed); initial_hash = digest_state(model)
                schedules = sample_schedule(rs, condition, seed, 24576)

                def observe(step):
                    nonlocal best
                    entry = {"step": step, "scores": {}}
                    for domain in ("natural", "dev"):
                        p = probabilities(model, dd[domain][0], deadline=deadline)
                        entry["scores"][domain] = compact(measure(rs[domain], p, ds[domain]))
                        if domain == "dev":
                            _save_predictions(folder / f"step{step}-dev.json.gz", rs[domain], p)
                    for domain, current in probe_rows.items():
                        p = probabilities(model, probe_data[domain][0], deadline=deadline)
                        entry["scores"][domain + "_probe"] = compact(measure(current, p, []))
                    entry["train_objective_ce_probe"] = sum(
                        amount / 64 * entry["scores"][d if d == "natural" else d + "_probe"]["metrics"]["teacher_cross_entropy"]
                        for d, amount in MIXTURES[condition].items())
                    metric = entry["scores"]["dev"]["metrics"]["teacher_kl"]
                    curve.append(entry)
                    if best is None or metric < best["metric"]:
                        best = {"step": step, "metric": metric, "state": copy.deepcopy(model.state_dict())}
                    write_json(folder / "curve.json", curve)
                    print(name, step, "devKL", round(metric, 6), flush=True)

                fit(model, dd, schedules, CHECKPOINTS, observe, deadline)
                model.load_state_dict(best["state"]); model.eval()
                binding = {"protocol_sha256": ident["protocol_sha256"], "mode": "terrain",
                           "hidden": hidden, "condition": condition, "seed": seed, "step": best["step"]}
                export_model(folder / "model.json", model, binding)
                portable = RelationCPU.load(folder / "model.json")
                scores = {}; forward_error = export_error = 0.
                for domain, current in rs.items():
                    p = probabilities(model, dd[domain][0], deadline=deadline)
                    actual = measure(current, p, ds.get(domain, []))
                    scores[domain] = actual if domain == "dev" else compact(actual)
                    _save_predictions(folder / (domain + "-predictions.json.gz"), current, p)
                    indices = _portable_indices(current, 64)
                    check = slice_tensors(dd[domain], indices)
                    independent = probabilities(model, check[0], independent=True, deadline=deadline)
                    forward_error = max(forward_error, float(np.max(np.abs(independent - p[indices]))))
                    for index in indices[:8]:
                        export_error = max(export_error, float(np.max(np.abs(np.asarray(portable.predict(current[index])) - p[index]))))
                if max(forward_error, export_error) > 1e-5:
                    raise ValueError("new encoding independent/export forward differs")
                torch.save({"schema": "jungle-brainking-terra-checkpoint-v1", "spec": spec,
                            "model": model.state_dict(), "binding": binding}, folder / "selected.pt")
                trial = {"mode": "terrain", "hidden": hidden, "data_condition": condition,
                         "seed": seed, "spec": spec, "parameters": sum(p.numel() for p in model.parameters()),
                         "initial_sha256": initial_hash, "selected_step": best["step"],
                         "selected_sha256": digest_state(model), "binding": binding, "scores": scores,
                         "exposure": exposure(schedules, rs, best["step"]),
                         "full_exposure": exposure(schedules, rs, 24576), "optimization_steps": 24576,
                         "independent_forward_error": forward_error, "export_error": export_error,
                         "elapsed_seconds": time.perf_counter() - tick}
                for field, file in (("path", "model.json"), ("checkpoint_path", "selected.pt"), ("curve_path", "curve.json")):
                    trial[field] = (folder / file).relative_to(root).as_posix()
                    trial[field.replace("path", "sha256")] = sha256_file(folder / file)
                trial["artifact_bytes"] = _bytes(folder)
                write_json(folder / "result.json", trial); trials.append(trial)
                write_json(output / "progress.json", {"trials": trials, "planned": 12})
                del model, portable, best, schedules, dd, probe_data
                gc.collect()
                if _bytes(output) > cfg["limits"]["artifact_bytes"]:
                    raise ValueError("BrainKing Terra training storage budget exceeded")
        del data; gc.collect()
    report = {"schema": TRAINING_SCHEMA, **ident, "trials": trials, "historical": old,
              "new_trials": 12, "historical_trials": 6, "optimization_steps": 294912,
              "data_audit": audit, "elapsed_seconds": time.perf_counter() - started,
              "artifact_bytes": _bytes(output), "confirmation_opened": False, "new_teacher_calls": 0}
    write_json(output / "result.json", report)
    return report


def _decision_metrics(rows, p, decisions):
    """Independent vector reduction for the frozen child-choice diagnostics."""
    lookup = {r["id"]: i for i, r in enumerate(rows)}; groups = defaultdict(list)
    for decision in decisions:
        if not decision["all_children_nonterminal"] or decision["gap"] < .05:
            continue
        if not all(i in lookup for i in decision["children"]):
            continue
        positions = [lookup[i] for i in decision["children"]]
        utilities = p[positions, 1] - p[positions, 0]
        ties = utilities.max() - utilities <= 1e-8
        truth = np.asarray(decision["parent_utilities"], dtype=np.float64)
        best = truth.max()
        groups[decision["group_id"]].append([float(best - truth[ties].mean()),
            float(((best - truth[ties]) <= .01).mean()), float(ties.sum() > 1)])
    if not groups:
        return {"decision_groups": 0, "components": 0}
    average = np.asarray([np.mean(v, axis=0) for v in groups.values()]).mean(axis=0)
    names = ("teacher_utility_regret", "top_choice_accuracy", "prediction_tie_fraction")
    return {**dict(zip(names, map(float, average))), "decision_groups": sum(map(len, groups.values())),
            "components": len(groups)}


def _error(actual, recorded):
    if (any(k not in recorded for k in actual)
            or any(not isinstance(recorded[k], (int, float))
                   or not np.isfinite(recorded[k]) or not np.isfinite(v)
                   for k, v in actual.items())):
        raise ValueError("saved metric fields differ")
    return max((abs(v - recorded[k]) for k, v in actual.items()), default=0.)


def _validate_trial_identity(trial, protocol_sha256):
    hidden = trial.get("hidden"); condition = trial.get("data_condition"); seed = trial.get("seed")
    spec = {"hidden": hidden, "mode": "terrain", "mirror": True}
    binding = {"protocol_sha256": protocol_sha256, "mode": "terrain", "hidden": hidden,
               "condition": condition, "seed": seed, "step": trial.get("selected_step")}
    if (type(hidden) is not int or hidden not in WIDTHS or condition not in CONDITIONS
            or type(seed) is not int or seed not in SEEDS or trial.get("mode") != "terrain"
            or trial.get("spec") != spec or trial.get("binding") != binding
            or type(trial.get("selected_step")) is not int
            or trial.get("selected_step") not in CHECKPOINTS or trial.get("optimization_steps") != 24576):
        raise ValueError("selected Terra width/source-mixture identity differs")


def verify(root, protocol):
    root = Path(root); cfg = config(root, protocol); base = root / cfg["output"]
    if (base / "verification.json").exists():
        raise FileExistsError("completed verification must not be overwritten")
    result = json.loads((base / "training/result.json").read_text()); current = metadata(root, root / protocol)
    expected = {(h, c, s) for h in WIDTHS for c in CONDITIONS for s in SEEDS}
    if (result.get("schema") != TRAINING_SCHEMA or result.get("git_dirty")
            or result.get("confirmation_opened") or result.get("new_teacher_calls", 0)
            or result["code_sha256"] != current["code_sha256"]
            or result["protocol_sha256"] != current["protocol_sha256"]
            or len(result["trials"]) != 12
            or {(t["hidden"], t["data_condition"], t["seed"]) for t in result["trials"]} != expected):
        raise ValueError("complete clean frozen BrainKing Terra training is required")
    started = time.perf_counter(); deadline = started + cfg["verification_seconds"]
    rows, _ = load(root, cfg)
    if historical(root, cfg) != result["historical"]:
        raise ValueError("reused C100 controls changed")
    decisions = json.loads((root / cfg["inputs"]["decisions"]["path"]).read_text())
    saved_probes = json.loads((base / "training/curve-probes.json").read_text())
    for domain in ("brainking", "c100000"):
        if saved_probes[domain] != [rows[domain][i]["id"] for i in source_probe_indices(rows[domain])]:
            raise ValueError("fixed whole-component probe membership differs")
    maximum = 0.; curve_points = saved_rows = forwards = 0; schedule_cache = {}
    for trial in result["trials"]:
        if time.perf_counter() >= deadline:
            raise TimeoutError("BrainKing Terra verification wall budget exceeded")
        _validate_trial_identity(trial, result["protocol_sha256"])
        for field in ("path", "checkpoint_path", "curve_path"):
            if sha256_file(root / trial[field]) != trial[field.replace("path", "sha256")]:
                raise ValueError("selected artifacts changed")
        folder = (root / trial["path"]).parent
        curve = json.loads((root / trial["curve_path"]).read_text())
        if [e["step"] for e in curve] != CHECKPOINTS:
            raise ValueError("checkpoint coverage differs")
        dev_ds = decision_sets(rows["dev"], decisions)
        for entry in curve:
            p = predictions(folder / f"step{entry['step']}-dev.json.gz", rows["dev"])
            maximum = max(maximum, _error(independent_metrics(rows["dev"], p), entry["scores"]["dev"]["metrics"]))
            for name, selected in (("decisions", dev_ds), ("same_inventory_decisions", [d for d in dev_ds if d["same_inventory"]])):
                maximum = max(maximum, _error(_decision_metrics(rows["dev"], p, selected), entry["scores"]["dev"][name]))
            curve_points += 1
        earliest = min(curve, key=lambda e: e["scores"]["dev"]["metrics"]["teacher_kl"])["step"]
        if earliest != trial["selected_step"]:
            raise ValueError("earliest strict common-dev selection differs")
        cp = torch.load(root / trial["checkpoint_path"], map_location="cpu", weights_only=True)
        model = RelationNetwork(trial["spec"], seed=trial["seed"])
        if (cp.get("schema") != "jungle-brainking-terra-checkpoint-v1"
                or cp["spec"] != trial["spec"] or cp["binding"] != trial["binding"]
                or digest_state(model) != trial["initial_sha256"]
                or sum(p.numel() for p in model.parameters()) != trial["parameters"]):
            raise ValueError("checkpoint initialization, representation or binding differs")
        model.load_state_dict(cp["model"])
        if digest_state(model) != trial["selected_sha256"]:
            raise ValueError("selected checkpoint state differs")
        document = json.loads((root / trial["path"]).read_text()); cpu = RelationCPU(document)
        if document["provenance"] != trial["binding"]:
            raise ValueError("portable binding differs")
        for key, value in model.state_dict().items():
            if not np.array_equal(value.numpy().astype(np.float64), np.asarray(document["weights"][key])):
                raise ValueError("portable/checkpoint weights differ")
        rs = _source_rows(rows, trial["data_condition"])
        cache_key = (trial["data_condition"], trial["seed"])
        if cache_key not in schedule_cache:
            schedule_cache[cache_key] = sample_schedule(rs, trial["data_condition"], trial["seed"], 24576)
        schedule = schedule_cache[cache_key]
        if (trial["exposure"] != exposure(schedule, rs, trial["selected_step"])
                or trial["full_exposure"] != exposure(schedule, rs, 24576)):
            raise ValueError("selected/full domain sampling exposure differs")
        for domain, current_rows in rs.items():
            p = predictions(folder / (domain + "-predictions.json.gz"), current_rows)
            actual = independent_metrics(current_rows, p)
            actual.update(rows=len(current_rows), components=len({r["group_id"] for r in current_rows}))
            maximum = max(maximum, _error(actual, trial["scores"][domain]["metrics"]))
            if domain in ("natural", "dev"):
                current_ds = decision_sets(current_rows, decisions)
                for name, selected in (("decisions", current_ds), ("same_inventory_decisions", [d for d in current_ds if d["same_inventory"]])):
                    maximum = max(maximum, _error(_decision_metrics(current_rows, p, selected), trial["scores"][domain][name]))
            saved_rows += len(current_rows)
            for index in (0, len(current_rows) // 2, len(current_rows) - 1):
                maximum = max(maximum, float(np.max(np.abs(np.asarray(cpu.predict(current_rows[index])) - p[index]))))
                forwards += 1
        del cp, model, cpu, document
    if maximum > 1e-5:
        raise ValueError("saved metrics/independent forward differ")
    report = {"schema": VERIFICATION_SCHEMA, "passed": True, "trajectories": 12,
              "training_result_sha256": sha256_file(base / "training/result.json"),
              "curve_points_checked": curve_points, "selected_prediction_rows_checked": saved_rows,
              "portable_forwards": forwards, "max_error": maximum,
              "selected_and_full_sampling_verified": True, "historical_controls_verified": 6,
              "confirmation_opened": False, "new_teacher_calls": 0,
              "elapsed_seconds": time.perf_counter() - started}
    write_json(base / "verification.json", report)
    return report


def analyze(root, protocol):
    root = Path(root); cfg = config(root, protocol); base = root / cfg["output"]
    result = json.loads((base / "training/result.json").read_text())
    receipt = json.loads((base / "verification.json").read_text())
    if (receipt.get("schema") != VERIFICATION_SCHEMA or not receipt.get("passed")
            or receipt.get("trajectories") != 12
            or receipt["training_result_sha256"] != sha256_file(base / "training/result.json")):
        raise ValueError("training must be verified before analysis")
    summary = {}; selections = []; learning = []; members = result["trials"] + result["historical"]
    for hidden in WIDTHS:
        summary[str(hidden)] = {}
        for condition in CONDITIONS + ["C100"]:
            group = sorted([t for t in members if t["spec"]["hidden"] == hidden and t["data_condition"] == condition], key=lambda t: t["seed"])
            if len(group) != 3 or [t["seed"] for t in group] != SEEDS:
                raise ValueError("analysis cell lacks the three prescribed seeds")
            domains = {d: {k: float(np.mean([t["scores"][d]["metrics"][k] for t in group])) for k in METRICS}
                       for d in group[0]["scores"]}
            mixture = {"natural": 48, "restart": 16} if condition == "C100" else MIXTURES[condition]
            objective = sum(amount / 64 * domains[d]["teacher_cross_entropy"] for d, amount in mixture.items())
            regrets = [t["scores"]["dev"]["same_inventory_decisions"].get("teacher_utility_regret") for t in group]
            cell = {"parameters": group[0]["parameters"], "seeds": SEEDS,
                    "selected_steps": [t["selected_step"] for t in group], "domains": domains,
                    "dev_ce_seed_sd": float(np.std([t["scores"]["dev"]["metrics"]["teacher_cross_entropy"] for t in group], ddof=1)),
                    "train_domain_mass": {d: amount / 64 for d, amount in mixture.items()},
                    "train_objective_ce": objective, "dev_minus_training_ce": domains["dev"]["teacher_cross_entropy"] - objective,
                    "same_inventory_regret": float(np.mean(regrets)) if all(v is not None for v in regrets) else None,
                    "reused": condition == "C100"}
            summary[str(hidden)][condition] = cell
            for trial in group:
                record = {"hidden": hidden, "data": condition, "seed": trial["seed"],
                          "reused": condition == "C100", "parameters": trial["parameters"],
                          "selected_step": trial["selected_step"], "model_path": trial["path"],
                          "model_sha256": trial["sha256"],
                          "same_inventory_regret": trial["scores"]["dev"]["same_inventory_decisions"].get("teacher_utility_regret")}
                for domain in ("natural", "dev", "brainking", "restart"):
                    record[domain + "_ce"] = trial["scores"].get(domain, {}).get("metrics", {}).get("teacher_cross_entropy")
                selections.append(record)
                for entry in json.loads((root / trial["curve_path"]).read_text()):
                    row = {"hidden": hidden, "data": condition, "seed": trial["seed"],
                           "reused": condition == "C100", "step": entry["step"]}
                    for domain in ("natural", "dev", "brainking_probe", "restart_probe"):
                        row[domain + "_ce"] = entry["scores"].get(domain, {}).get("metrics", {}).get("teacher_cross_entropy")
                    row["dev_kl"] = entry["scores"]["dev"]["metrics"]["teacher_kl"]
                    learning.append(row)
    paired = []
    for hidden in WIDTHS:
        for a, b in (("B50", "C100"), ("B50C100", "C100"), ("B50C100", "B50")):
            cell = summary[str(hidden)]
            for seed in SEEDS:
                left = next(t for t in members if t["spec"]["hidden"] == hidden and t["seed"] == seed and t["data_condition"] == a)
                right = next(t for t in members if t["spec"]["hidden"] == hidden and t["seed"] == seed and t["data_condition"] == b)
                paired.append({"contrast": a + "-" + b, "hidden": hidden, "seed": seed,
                               "dev_ce_difference": left["scores"]["dev"]["metrics"]["teacher_cross_entropy"] - right["scores"]["dev"]["metrics"]["teacher_cross_entropy"]})
    comparisons = {str(h): {a + "-" + b: summary[str(h)][a]["domains"]["dev"]["teacher_cross_entropy"] - summary[str(h)][b]["domains"]["dev"]["teacher_cross_entropy"]
                            for a, b in (("B50", "C100"), ("B50C100", "C100"), ("B50C100", "B50"))} for h in WIDTHS}
    width_deltas = {c: summary["512"][c]["domains"]["dev"]["teacher_cross_entropy"] - summary["128"][c]["domains"]["dev"]["teacher_cross_entropy"] for c in CONDITIONS + ["C100"]}
    report = {"schema": "jungle-brainking-terra-analysis-v1", "summary": summary,
              "comparisons_dev_ce": comparisons, "width_512_minus_128_dev_ce": width_deltas,
              "paired_seed_comparisons": paired, "verification": receipt,
              "training_result_sha256": receipt["training_result_sha256"],
              "training_seconds": result["elapsed_seconds"], "artifact_bytes": _bytes(base / "training"),
              "optimization_steps": result["optimization_steps"],
              "scope": "observed old dev; source mixture and width comparison; no independent confirmation",
              "match_seed": 1729, "training_summary_seed_count": 3,
              "old_control_mass_differs": True}
    output = base / "analysis"; output.mkdir(exist_ok=False)
    write_json(output / "summary.json", report)
    for name, records in (("models.csv", selections), ("learning-curves.csv", learning), ("paired-seeds.csv", paired)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(records)
    return report
