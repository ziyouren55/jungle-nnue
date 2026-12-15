"""Opt-in terrain-v3 C++ Float64 evaluator with a checked binary export."""
from array import array
import ctypes as ct
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

from ..pikafish_transfer.inference import NUMERICS, weight_shapes
from ..pikafish_transfer.relation_inference import RelationCPU
from ..pikafish_transfer.relations_v3 import dimensions, table, validate_spec
from ..pikafish_transfer.terrain_lookup import terrain_lookup

ABI = 'jungle-terra-native-f64-v1'
SCHEMA = 'jungle-terra-native-artifact-v1'
SPEC = {'mode': 'terrain', 'hidden': 512, 'mirror': True}
ORDER = ('pieces.weight', 'hidden_bias', 'fc0.weight', 'fc0.bias',
         'fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias')
TABLE_SHAPE = [17, 63, 63, 17]
FLAGS = ('-std=c++17', '-O3', '-shared', '-fPIC', '-fno-fast-math',
         '-ffp-contract=off', '-fno-tree-vectorize', '-Wall', '-Wextra', '-Werror')


def digest(data):
    return sha256(data).hexdigest()


def platform_check():
    if sys.byteorder != 'little' or array('I').itemsize != 4 or array('d').itemsize != 8:
        raise ValueError('native artifact requires little-endian uint32/float64')


def shapes():
    return {k: list(v) for k, v in weight_shapes(
        SPEC, spec_validator=validate_spec, dimensions=dimensions).items()}


def build(root, output, compiler='c++'):
    source = Path(root) / 'engine/native/terra_f64.cpp'
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    library = output / 'libjungle_terra_f64.so'
    command = [compiler, *FLAGS, str(source), '-o', str(library)]
    subprocess.run(command, check=True, capture_output=True, timeout=60)
    receipt = {'source_sha256': digest(source.read_bytes()), 'library_sha256': digest(library.read_bytes()),
               'flags': list(FLAGS), 'compiler': subprocess.check_output([compiler, '--version'], text=True).splitlines()[0]}
    (output / 'build.json').write_text(json.dumps(receipt, indent=2) + chr(10))
    return library, receipt


def export_model(source, destination, expected_sha256):
    platform_check()
    source, destination = Path(source), Path(destination)
    raw = source.read_bytes()
    if digest(raw) != expected_sha256:
        raise ValueError('source model hash differs')
    document = json.loads(raw)
    checked = RelationCPU(document)
    if checked.spec != SPEC:
        raise ValueError('native E1b requires PT-Terra-H512 with mirror')
    weights = array('d')
    for name in ORDER:
        value = document['weights'][name]
        if len(shapes()[name]) == 2:
            for row in value:
                weights.extend(row)
        else:
            weights.extend(value)
    relations = array('I', [0]) * (17 * 63 * 63 * 17)
    for piece, sources in enumerate(terrain_lookup()):
        for square, entries in enumerate(sources):
            for target, ids, _ in entries:
                start = ((piece * 63 + square) * 63 + target) * 17
                relations[start:start+17] = array('I', ids)
    destination.mkdir(parents=True, exist_ok=True)
    meta = {'schema': SCHEMA, 'abi': ABI, 'endian': 'little', 'dtype': 'float64',
            'spec': SPEC, 'dimensions': 3684, 'numerics': NUMERICS, 'classes': ['win', 'loss', 'draw'],
            'source_sha256': expected_sha256, 'vocabulary_sha256': table('terrain').sha256,
            'encoding': dict(table('terrain').contract), 'weight_order': list(ORDER), 'weight_shapes': shapes()}
    for name, values in [('weights.f64', weights), ('relations.u32', relations)]:
        data = values.tobytes()
        (destination / name).write_bytes(data)
        meta[name] = {'sha256': digest(data), 'size': len(data)}
    (destination / 'model.json').write_text(json.dumps(meta, indent=2) + chr(10))
    return destination / 'model.json'


class Trace(ct.Structure):
    _fields_ = [('count', ct.c_int * 2), ('ids', (ct.c_int * 256) * 2),
                ('mirrored', ct.c_int * 2), ('context', ct.c_double * 17),
                ('front', (ct.c_double * 512) * 2), ('product', ct.c_double * 512),
                ('first', ct.c_double * 32), ('h0', ct.c_double * 64), ('h1', ct.c_double * 64),
                ('logits', ct.c_double * 3), ('probabilities', ct.c_double * 3)]


class NativeEvaluator:
    """Constant model, independent call buffers; each search owns its evaluator."""
    def __init__(self, artifact, library, expected_sha256, expected_artifact_sha256=None):
        platform_check()
        artifact = Path(artifact)
        raw = artifact.read_bytes()
        if expected_artifact_sha256 is not None and digest(raw) != expected_artifact_sha256:
            raise ValueError('native artifact manifest hash differs')
        meta = json.loads(raw)
        expected = {'schema': SCHEMA, 'abi': ABI, 'endian': 'little', 'dtype': 'float64',
                    'spec': SPEC, 'dimensions': 3684, 'numerics': NUMERICS,
                    'classes': ['win', 'loss', 'draw'], 'source_sha256': expected_sha256,
                    'vocabulary_sha256': table('terrain').sha256, 'encoding': dict(table('terrain').contract),
                    'weight_order': list(ORDER), 'weight_shapes': shapes()}
        if set(meta) != set(expected) | {'weights.f64', 'relations.u32'} or any(meta[k] != v for k, v in expected.items()):
            raise ValueError('native artifact identity, schema or layout differs')
        values = {}
        for name, kind, count in [('weights.f64', 'd', sum(math.prod(v) for v in shapes().values())),
                                  ('relations.u32', 'I', 17 * 63 * 63 * 17)]:
            data = (artifact.parent / name).read_bytes()
            if meta[name] != {'sha256': digest(data), 'size': len(data)} or len(data) != count * array(kind).itemsize:
                raise ValueError('native buffer hash or length differs')
            values[name] = array(kind)
            values[name].frombytes(data)
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.jungle_terra_abi.restype = ct.c_char_p
        self.lib.jungle_terra_trace_size.restype = ct.c_size_t
        if self.lib.jungle_terra_abi().decode() != ABI or self.lib.jungle_terra_trace_size() != ct.sizeof(Trace):
            raise ValueError('native ABI or trace layout differs')
        self.lib.jungle_terra_create.argtypes = [ct.POINTER(ct.c_double), ct.c_size_t,
                                               ct.POINTER(ct.c_uint32), ct.c_size_t, ct.c_char_p, ct.c_size_t]
        self.lib.jungle_terra_create.restype = ct.c_void_p
        self.lib.jungle_terra_destroy.argtypes = [ct.c_void_p]
        self.lib.jungle_terra_evaluate.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.c_int, ct.c_int,
                                                ct.c_int64, ct.c_int64, ct.c_int64, ct.c_int64,
                                                ct.POINTER(ct.c_double), ct.POINTER(Trace), ct.c_char_p, ct.c_size_t]
        self.lib.jungle_terra_evaluate.restype = ct.c_int
        self.lib.jungle_terra_benchmark.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.c_int, ct.c_int,
                                                  ct.c_int64, ct.c_int64, ct.c_int64, ct.c_int64,
                                                  ct.c_int, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
                                                  ct.c_char_p, ct.c_size_t]
        self.lib.jungle_terra_benchmark.restype = ct.c_int
        error = ct.create_string_buffer(256)
        weights, relations = values['weights.f64'], values['relations.u32']
        self.handle = self.lib.jungle_terra_create((ct.c_double * len(weights)).from_buffer(weights), len(weights),
                                                (ct.c_uint32 * len(relations)).from_buffer(relations), len(relations), error, len(error))
        if not self.handle:
            raise ValueError(error.value.decode())
        self.identity = {'abi': ABI, 'source_sha256': expected_sha256,
                         'artifact_sha256': digest(artifact.read_bytes()), 'library_sha256': digest(Path(library).read_bytes())}

    def close(self):
        if getattr(self, 'handle', None):
            self.lib.jungle_terra_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def probabilities(self, position, trace=None):
        if not self.handle:
            raise ValueError('closed native evaluator')
        counters = (position.ply, position.no_capture, position.rules.max_plies, position.rules.max_no_capture)
        if any(not 0 <= value < 2**63 for value in counters):
            raise ValueError('native counter exceeds int64')
        board = (ct.c_int * 63)(*position.board)
        out = (ct.c_double * 3)()
        error = ct.create_string_buffer(256)
        status = self.lib.jungle_terra_evaluate(self.handle, board, 63, position.side, *counters,
                                              out, ct.byref(trace) if trace is not None else None, error, len(error))
        if status:
            raise ValueError(error.value.decode())
        return tuple(out)

    def trace(self, position):
        item = Trace()
        self.probabilities(position, item)
        return {'views': [list(item.ids[i][:item.count[i]]) for i in range(2)],
                'mirrored': list(item.mirrored), 'context': list(item.context),
                'front': [list(x) for x in item.front],
                **{name: list(getattr(item, name)) for name in ('product', 'first', 'h0', 'h1', 'logits', 'probabilities')}}

    def core_seconds(self, position, repeats=1000):
        if not self.handle or type(repeats) is not int or not 1 <= repeats <= 100000:
            raise ValueError('invalid native benchmark')
        board = (ct.c_int * 63)(*position.board)
        seconds, out, error = ct.c_double(), (ct.c_double * 3)(), ct.create_string_buffer(256)
        status = self.lib.jungle_terra_benchmark(self.handle,board,63,position.side,position.ply,
            position.no_capture,position.rules.max_plies,position.rules.max_no_capture,
            repeats,ct.byref(seconds),out,error,len(error))
        if status:
            raise ValueError(error.value.decode())
        return seconds.value / repeats

    def __call__(self, position):
        win, loss, _ = self.probabilities(position)
        return win - loss
