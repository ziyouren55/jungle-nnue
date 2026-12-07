"""Independent NumPy and standard-library float inference; no torch import."""

import hashlib
import json
import math
from pathlib import Path

from .features import (DEFAULT_SPEC, FEATURE_SCHEMA, extract, feature_dimensions,
                       validate_spec)
from .vocabulary import vocabulary

MODEL_SCHEMA = "jungle-pikafish-transfer-float-json-v2"
NUMERICS = {"front_clip": 255.0 / 128.0, "product_divisor": 4.0,
            "activation_clip": 127.0 / 128.0, "first_scale": 2.0,
            "second_scale": 1.0, "context": "concatenate-at-fc0-once",
            "skip": "fc0[-2]-fc0[-1];W+s,L-s,D"}


def weight_shapes(spec, *, spec_validator=validate_spec, dimensions=feature_dimensions):
    spec = spec_validator(spec)
    h = spec["hidden"]
    return {"pieces.weight": (dimensions(spec), h), "hidden_bias": (h,),
            "fc0.weight": (32, h + 17), "fc0.bias": (32,),
            "fc1.weight": (32, 64), "fc1.bias": (32,),
            "fc2.weight": (3, 128), "fc2.bias": (3,)}


def _array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return value


def numpy_logits(model, inputs, *, spec_validator=validate_spec, dimensions=feature_dimensions):
    """Independent equations, consuming the model state and already checked batch."""
    import numpy as np
    spec = spec_validator(model["spec"] if isinstance(model, dict) else model.spec)
    source = model["weights"] if isinstance(model, dict) else model.state_dict()
    w = {k: np.asarray(_array(v), dtype=np.float64) for k, v in source.items()}
    ids, mask, context = [np.asarray(_array(v)) for v in inputs]
    if (ids.ndim != 3 or ids.shape[1] != 2 or mask.shape != ids.shape
            or context.shape != (ids.shape[0], 17)
            or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0) or np.any(ids >= dimensions(spec))
            or not np.isfinite(mask).all() or not np.isfinite(context).all()):
        raise ValueError("invalid independent transfer batch")
    a = (w["pieces.weight"][ids] * mask[..., None]).sum(2) + w["hidden_bias"]
    a = np.clip(a, 0, NUMERICS["front_clip"])
    half = spec["hidden"] // 2
    u = (a[:, :, :half] * a[:, :, half:] / 4).reshape(len(ids), spec["hidden"])
    first = np.concatenate((u, context), axis=1) @ w["fc0.weight"].T + w["fc0.bias"]
    def activation(value, scale):
        x = value / scale
        return np.concatenate((np.minimum(x * x, NUMERICS["activation_clip"]),
                               np.clip(x, 0, NUMERICS["activation_clip"])), axis=1)
    h0 = activation(first, 2.)
    h1 = activation(h0 @ w["fc1.weight"].T + w["fc1.bias"], 1.)
    logits = np.concatenate((h0, h1), axis=1) @ w["fc2.weight"].T + w["fc2.bias"]
    skip = first[:, -2] - first[:, -1]
    logits[:, 0] += skip
    logits[:, 1] -= skip
    return logits


def numpy_probabilities(model, inputs, **encoding):
    import numpy as np
    logits = numpy_logits(model, inputs, **encoding)
    exponents = np.exp(logits - logits.max(1, keepdims=True))
    return exponents / exponents.sum(1, keepdims=True)


def affine(matrix, bias, values):
    return [b + sum(w * x for w, x in zip(row, values)) for row, b in zip(matrix, bias)]


def paired_activation(values, scale):
    x = [v / scale for v in values]
    bound = NUMERICS["activation_clip"]
    return [min(v * v, bound) for v in x] + [min(bound, max(0., v)) for v in x]


class TransferCPU:
    model_schema = MODEL_SCHEMA
    feature_schema = FEATURE_SCHEMA
    spec_validator = staticmethod(validate_spec)
    dimensions = staticmethod(feature_dimensions)
    table = staticmethod(lambda spec: vocabulary(spec["relations"]))
    extract = staticmethod(extract)

    def __init__(self, document):
        if (document.get("schema") != self.model_schema
                or document.get("feature_schema") != self.feature_schema
                or document.get("classes") != ["win", "loss", "draw"]
                or document.get("numerics") != NUMERICS
                or not isinstance(document.get("provenance"), dict)):
            raise ValueError("unsupported portable transfer document")
        self.spec = self.spec_validator(document["spec"])
        table = self.table(self.spec)
        if (document.get("vocabulary_sha256") != table.sha256
                or document.get("dimensions") != self.dimensions(self.spec)):
            raise ValueError("portable transfer vocabulary differs")
        self.weights = document["weights"]
        shapes = weight_shapes(self.spec, spec_validator=self.spec_validator, dimensions=self.dimensions)
        if set(self.weights) != set(shapes):
            raise ValueError("portable transfer weight names differ")
        for key, shape in shapes.items():
            self._shape(self.weights[key], shape)
        self.document = document

    @classmethod
    def _shape(cls, value, shape):
        if not shape:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("nonfinite portable transfer weight")
        elif not isinstance(value, list) or len(value) != shape[0]:
            raise ValueError("portable transfer weight shape differs")
        else:
            for child in value:
                cls._shape(child, shape[1:])

    @classmethod
    def load(cls, path, expected_sha256=None):
        raw = Path(path).read_bytes()
        if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("portable transfer file hash differs")
        return cls(json.loads(raw))

    def logits(self, record):
        item = self.extract(record, self.spec)
        w = self.weights
        h = self.spec["hidden"]; half = h // 2; product = []
        for active in item.views:
            a = [b + sum(w["pieces.weight"][i][j] for i in active)
                 for j, b in enumerate(w["hidden_bias"])]
            a = [min(NUMERICS["front_clip"], max(0., x)) for x in a]
            product.extend(a[j] * a[j + half] / 4 for j in range(half))
        first = affine(w["fc0.weight"], w["fc0.bias"], product + list(item.context))
        h0 = paired_activation(first, 2.)
        h1 = paired_activation(affine(w["fc1.weight"], w["fc1.bias"], h0), 1.)
        logits = affine(w["fc2.weight"], w["fc2.bias"], h0 + h1)
        skip = first[-2] - first[-1]
        logits[0] += skip; logits[1] -= skip
        return tuple(logits)

    def predict(self, record):
        logits = self.logits(record)
        if not all(math.isfinite(v) for v in logits):
            raise ValueError("nonfinite transfer inference")
        values = [math.exp(v - max(logits)) for v in logits]
        total = sum(values)
        return tuple(v / total for v in values)


class PortableEvaluator:
    def __init__(self, document, expected_provenance=None):
        self.model = TransferCPU(document)
        if expected_provenance is not None and document["provenance"] != expected_provenance:
            raise ValueError("portable transfer provenance differs")

    @classmethod
    def load(cls, path, expected_sha256=None, expected_provenance=None):
        model = TransferCPU.load(path, expected_sha256)
        return cls(model.document, expected_provenance)

    def probabilities(self, position):
        from ..engine.context import observation
        return self.model.predict(observation(position))

    def __call__(self, position):
        win, loss, _ = self.probabilities(position)
        return win - loss
