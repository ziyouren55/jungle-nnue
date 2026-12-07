"""v3 encoding with the unchanged shared H128/product/32-32/WLD numerical core."""

import hashlib
import json
from pathlib import Path

import torch

from . import relations_v3 as features
from .inference import TransferCPU, NUMERICS, numpy_probabilities as base_probabilities
from .model import TransferNetwork, batch_features

MODEL_SCHEMA = "jungle-pikafish-relation-granularity-float-json-v3"


class RelationNetwork(TransferNetwork):
    spec_validator = staticmethod(features.validate_spec)
    dimensions = staticmethod(features.dimensions)

    def __init__(self, spec=None, seed=None):
        super().__init__(features.DEFAULT_SPEC if spec is None else spec, seed)


def batch(rows, spec):
    return batch_features([features.extract(r, spec) for r in rows])


def tensors(rows, spec):
    inputs = batch(rows, spec)
    targets = torch.tensor([r["target_wld"] for r in rows], dtype=torch.float32)
    weights = torch.tensor([r["weight"] for r in rows], dtype=torch.float32)
    if (targets.shape != (len(rows), 3) or not torch.isfinite(targets).all()
            or not ((targets >= 0) & (targets <= 1)).all()
            or not torch.allclose(targets.sum(1), torch.ones(len(rows)), atol=1e-6, rtol=0)
            or not torch.isfinite(weights).all() or not (weights > 0).all()):
        raise ValueError("invalid relation-v3 targets or weights")
    return inputs, targets, weights


def numpy_probabilities(model, inputs):
    return base_probabilities(model, inputs, spec_validator=features.validate_spec,
                              dimensions=features.dimensions)


class RelationCPU(TransferCPU):
    model_schema = MODEL_SCHEMA
    feature_schema = features.FEATURE_SCHEMA
    spec_validator = staticmethod(features.validate_spec)
    dimensions = staticmethod(features.dimensions)
    table = staticmethod(lambda spec: features.table(spec["mode"]))
    extract = staticmethod(features.extract)

    def __init__(self, document):
        super().__init__(document)
        if document.get("encoding") != self.table(self.spec).contract:
            raise ValueError("relation-v3 encoding contract differs")


def export_document(model, provenance):
    if not isinstance(provenance, dict):
        raise ValueError("explicit provenance required")
    current = features.table(model.spec["mode"])
    document = {"schema": MODEL_SCHEMA, "feature_schema": features.FEATURE_SCHEMA,
                "spec": dict(model.spec), "dimensions": features.dimensions(model.spec),
                "encoding": dict(current.contract), "vocabulary_sha256": current.sha256,
                "classes": ["win", "loss", "draw"], "numerics": dict(NUMERICS),
                "initialization": "matched-common-P-and-tail;T-zero-v1",
                "weights": {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()},
                "provenance": dict(provenance)}
    RelationCPU(document)
    return document


def export_model(path, model, provenance):
    raw = (json.dumps(export_document(model, provenance), ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False) + "\n").encode()
    with Path(path).open("xb") as stream:
        stream.write(raw)
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def fold_full(source):
    """Read-only sum folding; no optimizer state conversion or retraining equivalence."""
    if (getattr(source, "spec", {}).get("relations") != "both"
            and getattr(source, "spec", {}).get("mode") != "full"):
        raise ValueError("folding requires a full directed-relation network")
    spec = {"hidden": source.spec["hidden"], "mode": "dedup", "mirror": source.spec["mirror"]}
    result = RelationNetwork(spec, seed=source.initialization_seed)
    result.to(device=source.pieces.weight.device, dtype=source.pieces.weight.dtype)
    state = {k: v.detach().clone() for k, v in source.state_dict().items() if k != "pieces.weight"}
    weights = torch.zeros_like(result.pieces.weight)
    weights[:1008] = source.pieces.weight[:1008].detach()
    mapping = torch.tensor(features.table("dedup").old_to_new, device=weights.device)
    weights[1008:].index_add_(0, mapping, source.pieces.weight[1008:].detach())
    state["pieces.weight"] = weights
    result.load_state_dict(state)
    return result
