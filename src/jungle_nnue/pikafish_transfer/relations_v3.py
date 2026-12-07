"""Versioned rule-derived relation granularity; v2 geometry and IDs remain frozen."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from types import MappingProxyType

from ..captures import DENS, RIVER, TRAPS
from ..features import extract_features
from .features import TransferFeatures, MAX_ACTIVE, canonical_board, opposite_board
from .geometry import GEOMETRY_SCHEMA, relationship_edges
from .vocabulary import PIECE_FEATURES, vocabulary

FEATURE_SCHEMA = "jungle-pikafish-relation-granularity-context-v3"
TABLE_SCHEMA = "jungle-pikafish-relation-granularity-static-v3"
DEFAULT_SPEC = {"hidden": 128, "mode": "full", "mirror": True}
MODES = ("none", "full", "dedup", "relative", "terrain")


def validate_spec(spec):
    if (not isinstance(spec, dict) or set(spec) != set(DEFAULT_SPEC)
            or type(spec["hidden"]) is not int or not 2 <= spec["hidden"] <= 8192
            or spec["hidden"] % 2 or spec["mode"] not in MODES
            or type(spec["mirror"]) is not bool):
        raise ValueError("unsupported relation-v3 specification")
    return dict(spec)


def reverse(key):
    return key[3:] + key[:3]


def canonical_key(key):
    old = vocabulary("both").indices
    return min(key, reverse(key)) if reverse(key) in old else key


def terrain(square):
    if square in RIVER:
        return "water"
    if square in DENS.values():
        return "den"
    if square in TRAPS[1] or square in TRAPS[-1]:
        return "trap"
    return "land"


def shared_key(key, mode):
    if mode in ("full", "dedup"):
        return key
    s, r, x, t, q, y = key
    base = (s, r, t, q, int(reverse(key) in vocabulary("both").indices),
            y % 7 - x % 7, y // 7 - x // 7)
    if mode == "relative":
        return base
    if mode == "terrain":
        return base + (terrain(x), terrain(y), int(y in TRAPS[1 if s == 0 else -1]),
                       int(x in TRAPS[1 if t == 0 else -1]))
    raise ValueError("unsupported sharing mode")


@dataclass(frozen=True)
class RelationTable:
    mode: str
    keys: tuple
    indices: object
    old_to_new: tuple
    canonical: object
    sha256: str
    contract: object
    enemy_count: int
    friendly_count: int


@lru_cache(maxsize=5)
def table(mode):
    if mode not in MODES:
        raise ValueError("unsupported relation mode")
    old = vocabulary("both")
    canonical = {k: k if mode == "full" else canonical_key(k) for k in old.keys}
    mapped = {k: shared_key(c, mode) for k, c in canonical.items()} if mode != "none" else {}
    keys = tuple(sorted(set(mapped.values())))
    indices = {k: i for i, k in enumerate(keys)}
    old_to_new = tuple(indices[mapped[k]] for k in old.keys) if mapped else ()
    contract = {"schema": TABLE_SCHEMA, "mode": mode, "base_sha256": old.sha256,
                "geometry": GEOMETRY_SCHEMA, "key_rule": "canonical-then-signed-displacement-terrain-v1"}
    raw = json.dumps({**contract, "keys": keys}, sort_keys=True, separators=(",", ":")).encode()
    target = 3 if mode in ("full", "dedup") else 2
    enemy = sum(k[0] != k[target] for k in keys)
    return RelationTable(mode, keys, MappingProxyType(indices), old_to_new,
                         MappingProxyType(canonical), hashlib.sha256(raw).hexdigest(),
                         MappingProxyType(contract), enemy, len(keys) - enemy)


def dimensions(spec):
    return PIECE_FEATURES + len(table(validate_spec(spec)["mode"]).keys)


def board_indices(board, spec):
    spec = validate_spec(spec)
    board, mirrored = canonical_board(board, spec["mirror"])
    ids = [((0 if pc > 0 else 8) + abs(pc) - 1) * 63 + square
           for square, pc in enumerate(board) if pc]
    if spec["mode"] != "none":
        current = table(spec["mode"])
        old = vocabulary("both")
        active = relationship_edges(board, "both")
        if spec["mode"] == "full":
            relations = [current.old_to_new[old.index(k)] for k in active]
        else:
            active_set = set(active)
            if any(reverse(k) in old.indices and reverse(k) not in active_set for k in active):
                raise ValueError("mutual relation closure violated")
            canonical_active = {current.canonical[k] for k in active}
            relations = [current.indices[shared_key(k, spec["mode"])] for k in canonical_active]
        if len(relations) != len(set(relations)):
            raise ValueError("distinct canonical relations collide on a legal board")
        ids.extend(PIECE_FEATURES + i for i in relations)
    if len(ids) > MAX_ACTIVE or len(ids) != len(set(ids)):
        raise ValueError("invalid unique active relation-v3 IDs")
    return tuple(sorted(ids)), mirrored


def extract(record, spec=None):
    spec = validate_spec(DEFAULT_SPEC if spec is None else spec)
    base = extract_features(record)
    first, a = board_indices(record["board"], spec)
    second, b = board_indices(opposite_board(record["board"]), spec)
    return TransferFeatures((first, second), base.common_globals, (a, b))
