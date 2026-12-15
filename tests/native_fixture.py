"""Deterministic binary models shared by native-state and accumulator tests."""
from array import array
import json
from jungle_nnue.engine.native_terra import ABI, SCHEMA, SPEC, ORDER, digest, shapes
from jungle_nnue.pikafish_transfer.inference import NUMERICS
from jungle_nnue.pikafish_transfer.relations_v3 import table
from jungle_nnue.pikafish_transfer.terrain_lookup import terrain_lookup


def write_artifact(folder, safe_inputs=False):
    # Small deterministic network encoded directly; export/layout is covered by E1b.
    weights = array('d')
    for name in ORDER:
        shape = shapes()[name]
        count = shape[0] * shape[1] if len(shape) == 2 else shape[0]
        block = array('d', [0.]) * count
        if name == 'fc2.bias':
            block[0], block[1] = .2, -.1
        if name == 'pieces.weight':
            for i in range(3684):
                block[i * 512] = (i % 7) * .01
                block[i * 512 + 256] = .02
                if safe_inputs:
                    block[i * 512 + 1] = (i % 5 - 2) / 256
                    block[i * 512 + 257] = 1 / 64
        if name == 'fc0.weight':
            block[0] = .1
            if safe_inputs:
                block[1] = .125
        if name == 'fc2.weight':
            block[0] = .3
        weights.extend(block)
    relations = array('I', [0]) * (17 * 63 * 63 * 17)
    for piece, sources in enumerate(terrain_lookup()):
        for square, entries in enumerate(sources):
            for target, ids, _ in entries:
                start = ((piece * 63 + square) * 63 + target) * 17
                relations[start:start+17] = array('I', ids)
    source_sha = 'a' * 64
    meta = dict(schema=SCHEMA, abi=ABI, endian='little', dtype='float64', spec=SPEC, dimensions=3684,
                numerics=NUMERICS, classes=['win', 'loss', 'draw'], source_sha256=source_sha,
                vocabulary_sha256=table('terrain').sha256, encoding=dict(table('terrain').contract),
                weight_order=list(ORDER), weight_shapes=shapes())
    for name, data in (('weights.f64', weights.tobytes()), ('relations.u32', relations.tobytes())):
        (folder / name).write_bytes(data)
        meta[name] = dict(sha256=digest(data), size=len(data))
    artifact = folder / 'model.json'
    artifact.write_text(json.dumps(meta))
    return artifact, source_sha
