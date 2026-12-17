"""Prepare matched C17 batches and immutable evidence; never run an optimizer."""
import json
import random
from pathlib import Path
import numpy as np
from .c15_collect import ROOT, checked, reference
from .playground_simd import read
from .restart_matches import _write

ARMS = ("deterministic-hard", "controlled-hard", "controlled-soft4")
BASE = ROOT / "artifacts/runs/rl-c17/coverage-v1"
OUTPUT = ROOT / "artifacts/runs/rl-c17/short-train-preparation-v1"


def matched_plan(pools, roots, anchors, control, seed):
    """Reject missing, mismatched, protected or held-out roots before batching."""
    ids = [r["id"] for r in roots if r["split"] == "fit"]
    if len(ids) != 384 or len(set(ids)) != 384:
        raise ValueError("expected 384 fit roots")
    by_id = {r["id"]: r for r in roots}
    for arm in ARMS:
        pool = pools[arm]
        if [r["root"] for r in pool] != ids:
            raise ValueError("matched fit-root supply differs")
        for row in pool:
            root = by_id[row["root"]]
            q = np.asarray(row["target"], dtype=float)
            if (row["state"] != root["position"] or row["family"] != root["board_family"]
                    or row["source_family"] != root["source_family"]):
                raise ValueError("matched complete root differs")
            if q.shape != (3,) or not np.isfinite(q).all() or (q < 0).any() or abs(q.sum()-1) > 1e-12:
                raise ValueError("invalid WLD target")
    if len(anchors) != 24 or len(control) != 24 or any(len(a) != 4 or len(c) != 16 for a, c in zip(anchors, control)):
        raise ValueError("teacher batch supply differs")
    order = list(range(384))
    random.Random(seed + 500).shuffle(order)
    return dict(seed=seed, root_order=[ids[i] for i in order],
                batches=[dict(step=i+1, pool_indices=order[16*i:16*i+16],
                              roots=[ids[j] for j in order[16*i:16*i+16]],
                              anchor_ids=anchors[i], teacher_control_ids=control[i]) for i in range(24)])


def immutable(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError("prepared evidence changed: " + path.name)
    else:
        _write(path, data)


def unprotected_holdout(heldout, roots, metrics):
    by_id = {r["id"]: r for r in roots}
    if {r["root"] for r in heldout} != {r["id"] for r in roots if r["split"] == "heldout"}:
        raise ValueError("held-out root supply differs")
    protected = {r["root"] for r in metrics if r["protected_overlap"]}
    clean = [dict(r, family=by_id[r["root"]]["family"]) for r in heldout if r["root"] not in protected]
    return clean, sorted(protected & {r["root"] for r in heldout})


def prepare():
    # Imports load frozen teacher inventories and weights, without constructing Adam.
    import torch
    from .c11_prepare import BASE as c11, PARENT
    from .c3_training import supervised_rows, batches
    from .pikafish_transfer.relation_model import RelationNetwork
    from .value_training import weight_hash

    receipt = read(ROOT / "docs/experiments/rl-c17/summary.json")
    for item in receipt["evidence"]:
        checked(item)
    roots = read(BASE / "roots.json")
    pool_refs = read(BASE / "pools.json")
    pools = {arm: read(checked(pool_refs["pools"][arm]["ref"])) for arm in ARMS}
    heldout = read(checked(pool_refs["heldout"]["ref"]))
    strict_heldout, excluded_heldout = unprotected_holdout(heldout, roots, receipt["root_metrics"])
    proto = read(BASE / "source-protocol.json")
    cp = c11 / "training/fit-1730/G8-L/step-000512.pt"
    model_ref = proto["binding"]["models"]["M1"]["source"]
    portable = read(checked(model_ref))
    spec = dict(mode="terrain", mirror=True, hidden=512)
    torch.set_num_threads(1)
    model = RelationNetwork(spec, seed=1743)
    model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True)["model"])
    weights = weight_hash(model)
    if weights != portable["provenance"]["weights_sha256"]:
        raise ValueError("checkpoint differs from frozen M1")
    teacher, _, _ = supervised_rows(ROOT, PARENT)
    seed = 1743
    anchor_indices = batches(teacher, dict(steps=24, domain_batch=dict(brainking=3, npz_restart=1)), seed+19, True).tolist()
    control_indices = batches(teacher, dict(steps=24, domain_batch=dict(brainking=12, npz_restart=4)), seed+20, True).tolist()
    anchors = [[teacher[j]["id"] for j in a] for a in anchor_indices]
    control = [[teacher[j]["id"] for j in a] for a in control_indices]
    plan = matched_plan(pools, roots, anchors, control, seed)
    ids = {j for a in anchor_indices + control_indices for j in a}
    teacher_rows = [teacher[j] for j in sorted(ids)]
    # Keep the older teacher data separate from the new empirical-policy targets.
    teacher_manifest = checked(PARENT["supervised_manifest"])
    teacher_info = read(teacher_manifest)
    teacher_train = teacher_manifest.parent / teacher_info["splits"]["train"]["path"]
    teacher_ref = reference(teacher_train)
    if teacher_ref["sha256"] != teacher_info["splits"]["train"]["sha256"]:
        raise ValueError("teacher training rows changed")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    immutable(OUTPUT / "sampler.json", plan)
    immutable(OUTPUT / "teacher-rows.json", teacher_rows)
    immutable(OUTPUT / "heldout-unprotected.json", strict_heldout)
    comparisons = [("controlled-soft4", "controlled-hard"), ("controlled-soft4", "deterministic-hard")]
    comparisons += [(arm, "M1") for arm in (*ARMS, "teacher-control")]
    config = dict(schema="jungle-c17-matched-short-train-v1", record_date="2026-12-17",
                  status="prepared_only", training_executed=False, seed=seed,
                  model="PT-Terra-H512", spec=spec, checkpoint=reference(cp),
                  start_model=model_ref, start_weights_sha256=weights,
                  optimizer=dict(name="Adam", learning_rate=5e-5, betas=[0.9, 0.999], eps=1e-8, weight_decay=0),
                  steps=24, checkpoint_selection="fixed final step 24, no held-out selection",
                  loss=dict(kind="cross_entropy_WLD", new_or_control_mass=0.85, teacher_anchor_mass=0.15),
                  batch=dict(new_roots_or_control=16, teacher_anchor=4,
                             teacher_anchor_domains=dict(brainking=3, npz_restart=1),
                             teacher_control_domains=dict(brainking=12, npz_restart=4)),
                  arms={**{a: pool_refs["pools"][a] for a in ARMS}, "teacher-control": dict(kind="old_teacher_WLD", use="teacher_control_ids")},
                  sampler=reference(OUTPUT / "sampler.json"), teacher_rows=reference(OUTPUT / "teacher-rows.json"),
                  teacher_manifest=reference(teacher_manifest), teacher_training_rows=teacher_ref,
                  teacher_selection=dict(parent_seed=PARENT["seed"], rows_per_domain=PARENT["training"]["control_rows_per_domain"]),
                  heldout=pool_refs["heldout"],
                  heldout_unprotected=dict(ref=reference(OUTPUT / "heldout-unprotected.json"), roots=len(strict_heldout),
                                           purpose="future model diagnostics use only unprotected held-out roots",
                                           excluded_roots=excluded_heldout),
                  coverage_receipt=reference(ROOT / "docs/experiments/rl-c17/summary.json"),
                  evaluation=dict(backend="simd-v23", nodes=3072, opening_plies=16,
                                  openings=reference(BASE / "future-eval.json"), families=32, reserve_families=16,
                                  swap_colors=True, comparisons=[list(p) for p in comparisons], games=384,
                                  primary=["controlled-soft4", "controlled-hard"],
                                  metrics="W/D/L, score, paired 20000-bootstrap CI by opening family",
                                  bootstrap_seed=74719, isolation="exclude every actual C17 source and controlled trajectory after public ply 8; reject whole family on collision; no outcome filtering",
                                  collection_records=reference(BASE / "records.json"),
                                  external_matches=False),
                  prospective_budget=dict(training_activity_seconds=600, internal_evaluation_activity_seconds=2400,
                                          cores=[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
                                          stop="input drift, nonfinite weights, zero-complete main search, budget expiry"),
                  requires="separate frozen training/evaluation runners and applicable validation before execution")
    path = ROOT / "configs/experiments/rl-c17/short-train.json"
    immutable(path, config)
    print(json.dumps(dict(config=reference(path), fit_roots=384, heldout_roots=128, steps=24, teacher_rows=len(teacher_rows), training_executed=False), ensure_ascii=False))


if __name__ == "__main__":
    prepare()
