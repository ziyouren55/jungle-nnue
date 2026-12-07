"""Full shared single-head float transfer with matched P/PT initialization."""

import math

import torch
from torch import nn

from .features import DEFAULT_SPEC, extract, feature_dimensions, validate_spec
from .vocabulary import PIECE_FEATURES

FRONT_CLIP = 255.0 / 128.0
ACTIVATION_CLIP = 127.0 / 128.0
TAIL_WIDTH = 32


def parameter_count(spec):
    spec = validate_spec(spec)
    h = spec["hidden"]
    return (feature_dimensions(spec) + 33) * h + 3043


def batch_features(items):
    """Pack checked features; valid ID zero is controlled only by its mask."""
    if not items:
        raise ValueError("nonempty transfer batch required")
    maximum = max(1, max(len(view) for f in items for view in f.views))
    ids = torch.zeros((len(items), 2, maximum), dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.float32)
    for row, features in enumerate(items):
        for view, active in enumerate(features.views):
            ids[row, view, :len(active)] = torch.tensor(active, dtype=torch.long)
            mask[row, view, :len(active)] = 1
    context = torch.tensor([f.context for f in items], dtype=torch.float32)
    return ids, mask, context


def batch(rows, spec=None):
    spec = validate_spec(DEFAULT_SPEC if spec is None else spec)
    return batch_features([extract(r, spec) for r in rows])


def tensors(rows, spec=None):
    inputs = batch(rows, spec)
    targets = torch.tensor([r["target_wld"] for r in rows], dtype=torch.float32)
    weights = torch.tensor([r["weight"] for r in rows], dtype=torch.float32)
    if (targets.shape != (len(rows), 3) or not torch.isfinite(targets).all()
            or not ((targets >= 0) & (targets <= 1)).all()
            or not torch.allclose(targets.sum(1), torch.ones(len(rows)), atol=1e-6, rtol=0)
            or not torch.isfinite(weights).all() or not (weights > 0).all()):
        raise ValueError("invalid transfer targets or weights")
    return inputs, targets, weights


def paired_activation(value, scale):
    normalized = value / scale
    return torch.cat((normalized.square().clamp(0, ACTIVATION_CLIP),
                      normalized.clamp(0, ACTIVATION_CLIP)), dim=-1)


class TransferNetwork(nn.Module):
    spec_validator = staticmethod(validate_spec)
    dimensions = staticmethod(feature_dimensions)

    def __init__(self, spec=None, seed=None):
        super().__init__()
        self.spec = self.spec_validator(DEFAULT_SPEC if spec is None else spec)
        self.initialization_seed = torch.initial_seed() if seed is None else seed
        if type(self.initialization_seed) is not int or not 0 <= self.initialization_seed < 2**64:
            raise ValueError("invalid initialization seed")
        h = self.spec["hidden"]
        self.pieces = nn.Embedding(self.dimensions(self.spec), h)
        self.hidden_bias = nn.Parameter(torch.zeros(h))
        self.fc0 = nn.Linear(h + 17, 32)
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(128, 3)
        generator = torch.Generator().manual_seed(self.initialization_seed)
        # T starts at zero; identical H/seed gives identical initial P/PT functions.
        # T rows receive gradients independently according to their active examples.
        with torch.no_grad():
            self.pieces.weight[:PIECE_FEATURES].normal_(0, .02, generator=generator)
            self.pieces.weight[PIECE_FEATURES:].zero_()
            for layer in (self.fc0, self.fc1, self.fc2):
                bound = 1 / math.sqrt(layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.uniform_(-bound, bound, generator=generator)
        if sum(p.numel() for p in self.parameters()) != (self.dimensions(self.spec) + 33) * h + 3043:
            raise ValueError("declared transfer parameter count differs")

    def forward(self, ids, mask, context):
        if (ids.ndim != 3 or ids.shape[1] != 2 or ids.dtype != torch.long
                or mask.shape != ids.shape or context.shape != (ids.shape[0], 17)):
            raise ValueError("invalid transfer tensor shapes")
        accumulated = (self.pieces(ids) * mask.unsqueeze(-1)).sum(2) + self.hidden_bias
        clipped = accumulated.clamp(0, FRONT_CLIP)
        half = self.spec["hidden"] // 2
        product = (clipped[:, :, :half] * clipped[:, :, half:] / 4).flatten(1)
        first = self.fc0(torch.cat((product, context), dim=1))
        a = paired_activation(first, 2.0)
        b = paired_activation(self.fc1(a), 1.0)
        logits = self.fc2(torch.cat((a, b), dim=1))
        skip = first[:, -2] - first[:, -1]
        return logits + torch.stack((skip, -skip, torch.zeros_like(skip)), dim=1)


def initialize(spec, seed):
    return TransferNetwork(spec, seed=seed)


PikaTransferNetwork = TransferNetwork
