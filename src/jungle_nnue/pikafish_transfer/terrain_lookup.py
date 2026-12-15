"""Opt-in exact terrain-v3 features for engine experiments only."""
from functools import lru_cache

from ..features import extract_features
from .features import TransferFeatures, canonical_board, opposite_board, MAX_ACTIVE
from .relations_v3 import table, validate_spec
from .vocabulary import vocabulary, PIECE_FEATURES


@lru_cache(maxsize=1)
def terrain_lookup():
    """Index canonical edges by signed source piece, square and target.

    The frozen vocabulary already resolves rank, terrain and friendship on
    two-piece boards. The only remaining dependency on a third piece is
    obstruction of a river jump. Both directions share the same blockers.
    """
    mapping = table('terrain')
    targets = [[{} for _ in range(63)] for _ in range(17)]
    for old, key in enumerate(vocabulary('both').keys):
        if mapping.canonical[key] != key:
            continue
        s, rank, source, t, other, dest = key
        piece = -rank if s else rank
        victim = -other if t else other
        ids = targets[piece][source].setdefault(dest, [0]*17)
        ids[victim] = PIECE_FEATURES + mapping.old_to_new[old]

    def entry(source, dest, ids):
        step = 1 if source//7 == dest//7 else 7
        between = tuple(range(min(source,dest)+step, max(source,dest), step))
        return dest, tuple(ids), between

    return tuple(tuple(tuple(entry(i,j,ids) for j,ids in target.items())
                       for i,target in enumerate(piece)) for piece in targets)


def indices(board, mirror, lookup):
    board, flipped = canonical_board(board, mirror)
    ids = []
    for src, pc in enumerate(board):
        if not pc:
            continue
        ids.append(((0 if pc>0 else 8) + abs(pc)-1)*63 + src)
        for dest, choices, between in lookup[pc][src]:
            feature = choices[board[dest]]
            if feature and (not between or not any(board[sq] for sq in between)):
                ids.append(feature)
    if len(ids)>MAX_ACTIVE or len(set(ids))!=len(ids):
        raise ValueError('terrain feature collision')
    return tuple(sorted(ids)), flipped


def extract_terrain(record, spec):
    spec = validate_spec(spec)
    if spec['mode'] != 'terrain':
        raise ValueError('terrain-v3 only')
    base = extract_features(record)
    lookup = terrain_lookup()
    board = record['board']
    first, a = indices(board, spec['mirror'], lookup)
    second, b = indices(opposite_board(board), spec['mirror'], lookup)
    return TransferFeatures((first,second), base.common_globals, (a,b))
