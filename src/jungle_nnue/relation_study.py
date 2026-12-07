"""Bounded three-scale relation-granularity study; never reads confirmation labels."""

import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .capacity_restart_training import align_padding
from .data.development import sha256_file
from .data.supervision_study import committed_config, group_mass, provenance
from .engine.teacher import write_json
from .large_data_training import load, probe_indices, slice_tensors, selected_exposure, CHECKPOINTS
from .leaf_transfer_training import measure, _save_predictions, _portable_indices
from .method_transfer import decision_sets
from .pikafish_transfer import relations_v3 as features
from .pikafish_transfer.relation_model import (RelationNetwork, RelationCPU, tensors, batch,
    export_model, numpy_probabilities, fold_full)
from .pikafish_transfer.model import TransferNetwork, batch as old_batch
from .restart_training import sample_schedule, fit, compact
from .supervision_training import digest_state

MODES = ["none", "full", "dedup", "relative", "terrain"]
CONDITIONS = {"N": None, "C10": "c10000", "C100": "c100000"}
SCHEMA = "jungle-relation-study-v1"
WIDTH_SCHEMA = "jungle-relation-width-study-v1"
WIDTH_MODES = ["dedup", "terrain"]


def layout(cfg):
    """Keep the original study fixed; give the width study a separate identity."""
    wide = cfg["schema"] == WIDTH_SCHEMA
    return (WIDTH_MODES, 512) if wide else (MODES, 128)


def width_reservations(root, cfg):
    """Reserve widened exports using the bound, completed H128 artifacts."""
    if cfg["schema"] != WIDTH_SCHEMA:
        return {}
    item = cfg["baseline_result"]
    if sha256_file(root / item["path"]) != item["sha256"]:
        raise ValueError("H128 resource reference changed")
    previous = json.loads((root / item["path"]).read_text())
    estimates = {}
    for trial in previous["trials"]:
        if trial["mode"] not in WIDTH_MODES:
            continue
        folder = (root / trial["path"]).parent
        total = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
        large = sum((root / trial[k]).stat().st_size for k in ("path", "checkpoint_path"))
        key = (trial["mode"], trial["data_condition"])
        reserve = int((4 * large + total - large) * 1.25)
        estimates[key] = max(estimates.get(key, 0), reserve)
    if set(estimates) != {(m, c) for m in WIDTH_MODES for c in CONDITIONS}:
        raise ValueError("H128 resource references are incomplete")
    return estimates


def config(root, path):
    cfg = committed_config(root, root / path)
    modes, hidden = layout(cfg)
    if (cfg["schema"] not in (SCHEMA, WIDTH_SCHEMA) or cfg["modes"] != modes
            or type(cfg.get("hidden", 128)) is not int or cfg.get("hidden", 128) != hidden
            or cfg["conditions"] != CONDITIONS
            or cfg["seeds"] != [1729, 1730, 1731] or cfg["checkpoints"] != CHECKPOINTS
            or cfg["training"] != {"steps": 24576, "optimizer": "Adam", "learning_rate": .001,
                "batch_size": 64, "mixed_batch": [48, 16], "threads": 2,
                "selection": "earliest strict minimum common dev component-equal KL"}):
        raise ValueError("three-scale relation-study contract differs")
    if cfg["schema"] == WIDTH_SCHEMA and (
            not 0 < cfg["limits"]["seconds"] <= 7200
            or not 0 < cfg["limits"]["artifact_bytes"] <= 3000000000
            or not 0 < cfg["verification_seconds"] <= 900):
        raise ValueError("width-study resource limits differ")
    return cfg


def probabilities(model, inputs, *, independent=False, deadline=float("inf")):
    output = []
    if independent:
        source = {"spec": model.spec, "weights": {k: v.detach().numpy().astype(np.float64)
                                                  for k, v in model.state_dict().items()}}
    for start in range(0, len(inputs[0]), 128):
        if time.perf_counter() >= deadline:
            raise TimeoutError("relation-study evaluation budget exceeded")
        current = tuple(v[start:start + 128] for v in inputs)
        with torch.no_grad():
            p = numpy_probabilities(source, current) if independent else model(*current).softmax(1).numpy().astype(np.float64)
        if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0):
            raise ValueError("invalid WLD probabilities")
        output.append(p)
    return np.concatenate(output)


def packed(rows, small_indices, mode, hidden=128):
    spec = {"hidden": hidden, "mode": mode, "mirror": True}
    data = align_padding({k: tensors(rows[k], spec) for k in ("natural", "dev", "c100000")})
    data["c10000"] = slice_tensors(data["c100000"], small_indices)
    return data


def metadata(root, path):
    result = provenance(root, path)
    result["code_sha256"] = {p.relative_to(root).as_posix(): sha256_file(p)
                             for p in (root / "src/jungle_nnue").rglob("*.py")}
    return result


def coverage(rows, data, mode, condition):
    table = features.table(mode); size = len(table.keys)
    domains = ["natural"] + ([CONDITIONS[condition]] if CONDITIONS[condition] else [])
    frequency = np.zeros(size, dtype=np.int64); component_codes = []; groups = {}
    active_counts = []
    for domain in domains:
        ids, mask, _ = data[domain][0]
        ids, mask = ids.numpy(), mask.numpy().astype(bool)
        valid = mask & (ids >= 1008)
        active_counts.extend(valid.sum(2).ravel().tolist())
        if not size:
            continue
        active = ids[valid] - 1008
        frequency += np.bincount(active, minlength=size)
        group_ids = []
        for row in rows[domain]:
            group_ids.append(groups.setdefault(row["group_id"], len(groups)))
        codes = np.broadcast_to(np.asarray(group_ids)[:, None, None], ids.shape)[valid]
        component_codes.append(codes * size + active)
    support = np.bincount(np.unique(np.concatenate(component_codes)) % size, minlength=size) if size else frequency
    ids, mask, _ = data["dev"][0]; ids = ids.numpy(); mask = mask.numpy().astype(bool)
    unseen = ((mask & (ids >= 1008)) & (np.pad(frequency, (1008, 0))[ids] == 0)).any(axis=(1, 2))
    target = 3 if mode in ("full", "dedup") else 2
    enemy = np.asarray([k[0] != k[target] for k in table.keys], dtype=bool)
    def bins(value):
        return {"0": int((value == 0).sum()), "1": int((value == 1).sum()),
                "2-5": int(((value >= 2) & (value <= 5)).sum()),
                "6-20": int(((value >= 6) & (value <= 20)).sum()), ">20": int((value > 20).sum())}
    return {"t_rows": size, "seen_t_rows": int((frequency > 0).sum()),
            "view_occurrence_support_bins": bins(frequency), "component_support_bins": bins(support),
            "enemy_support_bins": bins(frequency[enemy]), "friendly_support_bins": bins(frequency[~enemy]),
            "dev_rows_with_unseen_t": int(unseen.sum()),
            "dev_component_equal_unseen_fraction": float(np.dot(group_mass(rows["dev"]), unseen)),
            "active_t_per_view_mean": float(np.mean(active_counts)),
            "active_t_per_view_max": max(active_counts),
            "frequency_sha256": hashlib.sha256(frequency.tobytes()).hexdigest()}


def preflight(root, protocol):
    root = Path(root); cfg = config(root, protocol)
    modes, hidden = layout(cfg)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    started = time.perf_counter(); rows, small, audit = load(root, cfg)
    output = root / cfg["output"] / "preflight"; output.mkdir(parents=True, exist_ok=False)
    selected = rows["natural"][:32] + rows["c100000"][:32]
    fold_error = None
    if cfg["schema"] == SCHEMA:
        checkpoint = cfg["old_pt_checkpoint"]
        if sha256_file(root / checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError("old PT checkpoint changed")
        document = torch.load(root / checkpoint["path"], map_location="cpu", weights_only=True)
        old = TransferNetwork({"hidden": 128, "relations": "both", "mirror": True}, seed=1729)
        old.load_state_dict(document["model"])
        folded = fold_full(old)
        old_p = old(*old_batch(selected, old.spec)).detach().softmax(1).numpy()
        folded_p = probabilities(folded, batch(selected, folded.spec), independent=True)
        fold_error = float(np.max(np.abs(old_p - folded_p)))
        if fold_error > 1e-5:
            raise ValueError("trained checkpoint folding differs")
    results = {}; initial = None
    for mode in modes:
        if mode in ("dedup", "relative", "terrain"):
            reference = json.loads((root / "docs/experiments/pt-relation-optimization-review/audit.json").read_text())["modes"][mode]
            current = features.table(mode)
            mapping_hash = hashlib.sha256(json.dumps(current.old_to_new, separators=(",", ":")).encode()).hexdigest()
            if (len(current.keys) != reference["t_rows"] or current.enemy_count != reference["enemy"]
                    or current.friendly_count != reference["friendly"]
                    or mapping_hash != reference["old_to_new_mapping_sha256"]):
                raise ValueError("production mapping differs from the independent proposal audit")
        tick = time.perf_counter(); data = packed(rows, small, mode, hidden)
        preparation = time.perf_counter() - tick
        spec = {"hidden": hidden, "mode": mode, "mirror": True}
        model = RelationNetwork(spec, seed=1729)
        inputs = batch(selected, spec); p = probabilities(model, inputs)
        if initial is None:
            initial = p
        if float(np.max(np.abs(initial - p))) > 1e-7:
            raise ValueError("study modes do not share initial functions")
        # Timing uses training rows only; no development scores or model selection.
        subset = {k: slice_tensors(data[k], list(range(min(256, len(rows[k])))))
                  for k in ("natural", "c10000", "c100000")}
        timings = {}
        for condition, key in CONDITIONS.items():
            rs = {"natural": rows["natural"][:256]}
            dd = {"natural": subset["natural"]}
            if key:
                rs["restart"] = rows[key][:256]; dd["restart"] = subset[key]
            probe = RelationNetwork(spec, seed=1729)
            schedule = sample_schedule(rs["natural"], rs.get("restart"), 1729, 256)
            tick = time.perf_counter()
            fit(probe, dd, schedule, [0, 256], lambda _: None, float("inf"))
            timings[condition] = time.perf_counter() - tick
        results[mode] = {"parameters": sum(p.numel() for p in model.parameters()),
                         "vocabulary_sha256": features.table(mode).sha256,
                         "preparation_seconds": preparation, "256_step_seconds": timings,
                         "coverage": {c: coverage(rows, data, mode, c) for c in CONDITIONS}}
        write_json(output / "progress.json", results)
        del data; gc.collect()
    estimate = sum(sum(r["256_step_seconds"].values()) * (24576 / 256) * 3
                   + r["preparation_seconds"] for r in results.values())
    reservations = width_reservations(root, cfg)
    result = {"schema": "jungle-relation-preflight-v1", **metadata(root, root / protocol),
              "passed": True, "trained_checkpoint_fold_wld_max_error": fold_error,
              "fold_rows": len(selected) if fold_error is not None else 0,
              "hidden": hidden, "modes": results, "data_audit": audit,
              "estimated_optimization_seconds": estimate,
              "elapsed_seconds": time.perf_counter() - started, "new_teacher_calls": 0,
              "confirmation_opened": False, "probe_optimizer_steps": len(modes) * 3 * 256}
    if reservations:
        result["estimated_artifact_bytes"] = sum(reservations.values()) * len(cfg["seeds"])
        if result["estimated_artifact_bytes"] > cfg["limits"]["artifact_bytes"]:
            raise ValueError("widened export reservation exceeds storage budget")
    write_json(output / "result.json", result)
    return result


def run(root, protocol):
    root = Path(root); cfg = config(root, protocol); ident = metadata(root, root / protocol)
    modes, hidden = layout(cfg)
    planned = len(modes) * len(CONDITIONS) * len(cfg["seeds"])
    reservations = width_reservations(root, cfg)
    gate = json.loads((root / cfg["output"] / "preflight/result.json").read_text())
    if not gate["passed"] or gate["code_sha256"] != ident["code_sha256"] or gate["protocol_sha256"] != ident["protocol_sha256"]:
        raise ValueError("preflight source/protocol binding differs")
    if gate["estimated_optimization_seconds"] > cfg["limits"]["seconds"] * .8:
        raise ValueError("preflight cost rejects the declared trajectory budget")
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    started = time.perf_counter(); deadline = started + cfg["limits"]["seconds"]
    rows, small, _ = load(root, cfg)
    decisions = json.loads((root / cfg["inputs"]["decisions"]["path"]).read_text())
    output = root / cfg["output"] / "training"; output.mkdir(parents=True, exist_ok=False)
    trials = []
    for mode in modes:
        data = packed(rows, small, mode, hidden)
        spec = {"hidden": hidden, "mode": mode, "mirror": True}
        for seed in cfg["seeds"]:
            for condition, key in CONDITIONS.items():
                if reservations:
                    used_bytes = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
                    reserve = reservations[mode, condition]
                    if used_bytes + reserve > cfg["limits"]["artifact_bytes"]:
                        raise ValueError("not enough reserved space for the next widened trajectory")
                    previous_times = [t["elapsed_seconds"] for t in trials if t["mode"] == mode]
                    estimate = gate["modes"][mode]["256_step_seconds"][condition] * 96 + 30
                    if time.perf_counter() + max([estimate] + previous_times) * 1.25 >= deadline:
                        raise TimeoutError("not enough reserved time for the next widened trajectory")
                tick = time.perf_counter(); name = mode + "-" + condition + "-seed" + str(seed)
                folder = output / name; folder.mkdir()
                rs = {"natural": rows["natural"], "dev": rows["dev"]}
                dd = {"natural": data["natural"], "dev": data["dev"]}
                if key:
                    rs["restart"] = rows[key]; dd["restart"] = data[key]
                ds = {k: decision_sets(v, decisions) for k, v in rs.items() if k != "restart"}
                curve = []; best = None
                model = RelationNetwork(spec, seed=seed); initial_hash = digest_state(model)
                schedules = sample_schedule(rs["natural"], rs.get("restart"), seed, 24576)
                probe = probe_indices(rs["restart"]) if key else None
                probe_data = slice_tensors(dd["restart"], probe) if key else None
                def observe(step):
                    nonlocal best
                    entry = {"step": step, "scores": {}}
                    for domain in ("natural", "dev"):
                        p = probabilities(model, dd[domain][0], deadline=deadline)
                        entry["scores"][domain] = compact(measure(rs[domain], p, ds[domain]))
                        if domain == "dev":
                            _save_predictions(folder / f"step{step}-dev.json.gz", rs[domain], p)
                    if key:
                        p = probabilities(model, probe_data[0], deadline=deadline)
                        entry["scores"]["restart_probe"] = compact(measure([rs["restart"][i] for i in probe], p, []))
                    curve.append(entry)
                    metric = entry["scores"]["dev"]["metrics"]["teacher_kl"]
                    if best is None or metric < best["metric"]:
                        best = {"step": step, "metric": metric, "state": copy.deepcopy(model.state_dict())}
                    write_json(folder / "curve.json", curve)
                    print(name, step, "devKL", round(metric, 6), flush=True)
                full_exposure = fit(model, dd, schedules, CHECKPOINTS, observe, deadline)
                model.load_state_dict(best["state"]); model.eval()
                scores = {}; forward_error = export_error = 0.
                binding = {"protocol_sha256": ident["protocol_sha256"], "mode": mode,
                           "condition": condition, "seed": seed, "step": best["step"]}
                if cfg["schema"] == WIDTH_SCHEMA:
                    binding["hidden"] = hidden
                export_model(folder / "model.json", model, binding)
                portable = RelationCPU.load(folder / "model.json")
                for domain, current in rs.items():
                    p = probabilities(model, dd[domain][0], deadline=deadline)
                    scores[domain] = measure(current, p, ds.get(domain, []))
                    if domain != "dev":
                        scores[domain] = compact(scores[domain])
                    _save_predictions(folder / (domain + "-predictions.json.gz"), current, p)
                    indices = _portable_indices(current, 64)
                    check = slice_tensors(dd[domain], indices)
                    independent = probabilities(model, check[0], independent=True, deadline=deadline)
                    forward_error = max(forward_error, float(np.max(np.abs(independent - p[indices]))))
                    for i in indices[:8]:
                        export_error = max(export_error, float(np.max(np.abs(np.asarray(portable.predict(current[i])) - p[i]))))
                if max(forward_error, export_error) > 1e-5:
                    raise ValueError("new encoding independent/export forward differs")
                torch.save({"schema": "jungle-relation-checkpoint-v1", "spec": spec,
                            "model": model.state_dict(), "binding": binding}, folder / "selected.pt")
                trial = {"mode": mode, "data_condition": condition, "seed": seed, "spec": spec,
                         "parameters": sum(p.numel() for p in model.parameters()),
                         "initial_sha256": initial_hash, "selected_step": best["step"],
                         "selected_sha256": digest_state(model), "binding": binding, "scores": scores,
                         "exposure": selected_exposure(schedules, rs, best["step"]),
                         "full_exposure": full_exposure, "optimization_steps": 24576,
                         "independent_forward_error": forward_error, "export_error": export_error,
                         "elapsed_seconds": time.perf_counter() - tick}
                for field, file in (("path", "model.json"), ("checkpoint_path", "selected.pt"), ("curve_path", "curve.json")):
                    trial[field] = (folder / file).relative_to(root).as_posix()
                    trial[field.replace("path", "sha256")] = sha256_file(folder / file)
                write_json(folder / "result.json", trial); trials.append(trial)
                write_json(output / "progress.json", {"trials": trials, "planned": planned})
                if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > cfg["limits"]["artifact_bytes"]:
                    raise ValueError("training storage budget exceeded")
        del data; gc.collect()
    result = {"schema": ("jungle-relation-width-training-result-v1" if cfg["schema"] == WIDTH_SCHEMA
                         else "jungle-relation-training-result-v1"), **ident, "trials": trials,
              "elapsed_seconds": time.perf_counter() - started, "confirmation_opened": False,
              "new_teacher_calls": 0, "optimization_steps": planned * 24576}
    write_json(output / "result.json", result)
    return result
