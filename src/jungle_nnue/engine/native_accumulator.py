"""Exact-column Float64 ID deltas on lazy, reversible native frames."""
from __future__ import annotations
import ctypes as ct
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

from .native_search import CPosition, NativeResult, NativeSearcher
from .native_search import ABI as FULL_ABI, ALGORITHM as FULL_ALGORITHM, audit_native
from .native_terra import FLAGS, Trace, digest

ABI = 'jungle-search-native-acc-exact-f64-v1'
ACC_ABI = 'jungle-terra-acc-exact-f64-v1'
ALGORITHM = 'native_iterative_alpha_beta_pv_tt_acc_exact_f64_v1'
STAT_KEYS = ('pushes', 'pops', 'frames_ready', 'full_views', 'delta_views', 'mirror_refreshes', 'fallback_refreshes',
             'full_rows', 'delta_rows', 'unsafe_rows', 'feature_extractions', 'copy_bytes', 'state_copy_bytes',
             'peak_frames', 'safe_columns', 'unsafe_columns', 'restored')
SOURCES = ('engine/native/terra_f64.cpp', 'engine/native/terra_acc_f64.cpp', 'engine/native/terra_acc_f64.h',
           'engine/native/search_f64.cpp', 'engine/native/search_acc_f64.cpp')


class Stats(ct.Structure):
    _fields_ = [(key, ct.c_int64) for key in STAT_KEYS]

    def to_dict(self):
        return {key: getattr(self, key) for key in STAT_KEYS}


def build(root, output, compiler='c++'):
    root, output = Path(root), Path(output); output.mkdir(parents=True, exist_ok=True)
    library = output / 'libjungle_acc_search_f64.so'
    subprocess.run([compiler, *FLAGS, str(root / 'engine/native/terra_acc_f64.cpp'),
                    str(root / 'engine/native/search_acc_f64.cpp'), '-o', str(library)],
                   check=True, capture_output=True, timeout=60)
    return library, dict(sources={p: digest((root/p).read_bytes()) for p in SOURCES}, flags=list(FLAGS),
                         library_sha256=digest(library.read_bytes()),
                         compiler=subprocess.check_output([compiler, '--version'], text=True).splitlines()[0])


def configure(evaluator):
    lib = evaluator.lib
    lib.jungle_terra_acc_abi.restype = ct.c_char_p
    lib.jungle_terra_acc_stats_size.restype = ct.c_size_t
    if lib.jungle_terra_acc_abi().decode() != ACC_ABI or lib.jungle_terra_acc_stats_size() != ct.sizeof(Stats):
        raise ValueError('accumulator ABI or statistics layout differs')
    lib.jungle_terra_acc_create.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.c_int, ct.c_int,
        ct.c_int64, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_int, ct.c_char_p, ct.c_size_t]
    lib.jungle_terra_acc_create.restype = ct.c_void_p
    lib.jungle_terra_acc_destroy.argtypes = [ct.c_void_p]; lib.jungle_terra_acc_destroy.restype = None
    lib.jungle_terra_acc_push.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.c_int, ct.c_int,
        ct.c_int64, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_char_p, ct.c_size_t]
    lib.jungle_terra_acc_push.restype = ct.c_int
    lib.jungle_terra_acc_pop.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t]; lib.jungle_terra_acc_pop.restype = ct.c_int
    lib.jungle_terra_acc_evaluate.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(Trace), ct.c_char_p, ct.c_size_t]
    lib.jungle_terra_acc_evaluate.restype = ct.c_int
    lib.jungle_terra_acc_stats.argtypes = [ct.c_void_p, ct.POINTER(Stats), ct.c_char_p, ct.c_size_t]
    lib.jungle_terra_acc_stats.restype = ct.c_int
    lib.jungle_terra_acc_columns.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint8), ct.c_char_p, ct.c_size_t]
    lib.jungle_terra_acc_columns.restype = ct.c_int
    return lib


def column_mask(evaluator):
    lib = configure(evaluator); out, error = (ct.c_uint8 * 512)(), ct.create_string_buffer(256)
    if not evaluator.handle or lib.jungle_terra_acc_columns(evaluator.handle, out, error, len(error)):
        raise ValueError(error.value.decode() or 'closed accumulator model')
    return bytes(out)


class NativeAccumulator:
    def __init__(self, evaluator, position, capacity=401):
        if type(capacity) is not int or not 1 <= capacity <= 401:
            raise ValueError('invalid accumulator capacity')
        self.evaluator, self.lib = evaluator, configure(evaluator)
        p, error = CPosition.from_position(position), ct.create_string_buffer(256)
        self.handle = self.lib.jungle_terra_acc_create(evaluator.handle, p.board, 63, p.side, p.ply, p.nc, p.mp, p.mn,
                                                      capacity, error, len(error))
        if not self.handle or not self.evaluator.handle:
            raise ValueError(error.value.decode())
        self.positions = [position]

    def close(self):
        if getattr(self, 'handle', None):
            self.lib.jungle_terra_acc_destroy(self.handle); self.handle = None

    def __del__(self):
        self.close()

    def push(self, position):
        if not self.handle or not self.evaluator.handle:
            raise ValueError('closed accumulator')
        p, error = CPosition.from_position(position), ct.create_string_buffer(256)
        if self.lib.jungle_terra_acc_push(self.handle, p.board, 63, p.side, p.ply, p.nc, p.mp, p.mn, error, len(error)):
            raise ValueError(error.value.decode())
        self.positions.append(position)

    def pop(self):
        if not self.handle or not self.evaluator.handle:
            raise ValueError('closed accumulator')
        error = ct.create_string_buffer(256)
        if self.lib.jungle_terra_acc_pop(self.handle, error, len(error)):
            raise ValueError(error.value.decode())
        self.positions.pop()
        return self.positions[-1]

    def trace(self):
        if not self.handle or not self.evaluator.handle:
            raise ValueError('closed accumulator')
        item, out, error = Trace(), (ct.c_double * 3)(), ct.create_string_buffer(256)
        if self.lib.jungle_terra_acc_evaluate(self.handle, out, ct.byref(item), error, len(error)):
            raise ValueError(error.value.decode())
        return dict(views=[list(item.ids[v][:item.count[v]]) for v in range(2)], mirrored=list(item.mirrored),
                    context=list(item.context), front=[list(x) for x in item.front],
                    **{name: list(getattr(item, name)) for name in ('product', 'first', 'h0', 'h1', 'logits', 'probabilities')})

    def stats(self):
        out, error = Stats(), ct.create_string_buffer(256)
        if not self.handle or not self.evaluator.handle or self.lib.jungle_terra_acc_stats(self.handle, ct.byref(out), error, len(error)):
            raise ValueError(error.value.decode() or 'closed accumulator')
        return out.to_dict()


@dataclass(frozen=True)
class AccResult(NativeResult):
    cache_stats: dict | None = None

    def to_dict(self):
        return {**super().to_dict(), 'algorithm': ALGORITHM, 'native_abi': ABI, 'cache_stats': self.cache_stats}


class NativeAccSearcher(NativeSearcher):
    abi, result_class = ABI, AccResult

    def __init__(self, evaluator):
        super().__init__(evaluator)
        configure(evaluator)
        self.columns = column_mask(evaluator)
        self.identity.update(accumulator_abi=ACC_ABI, column_mask_sha256=digest(self.columns))
        self.lib.jungle_search_acc_last_stats.argtypes = [ct.POINTER(Stats)]
        self.lib.jungle_search_acc_last_stats.restype = ct.c_int

    def search(self, position, **limits):
        result = super().search(position, **limits); out = Stats()
        if self.lib.jungle_search_acc_last_stats(ct.byref(out)):
            raise ValueError('missing native accumulator statistics')
        stats = out.to_dict()
        validate_stats(stats, sum(self.columns))
        return replace(result, cache_stats=stats)


def validate_stats(stats, safe_columns):
    if set(stats) != set(STAT_KEYS) or any(type(v) is not int or v < 0 for v in stats.values()):
        raise ValueError('invalid cache statistics')
    if (stats['restored'] != 1 or stats['pushes'] != stats['pops'] or not 1 <= stats['peak_frames'] <= 65
        or stats['safe_columns'] != safe_columns or stats['unsafe_columns'] != 512-safe_columns
        or stats['full_views'] + stats['delta_views'] != 2*stats['frames_ready']
        or stats['feature_extractions'] != 2*stats['frames_ready'] or stats['frames_ready'] > stats['pushes']+1
        or stats['copy_bytes'] != stats['delta_views']*4096 or stats['state_copy_bytes'] != (stats['pushes']+1)*ct.sizeof(CPosition)):
        raise ValueError('cache accounting or restoration differs')


def audit_acc_native(state, decision, limits, portable, identity, safe_columns):
    r = decision['result']
    if (decision.get('native_identity') != identity or identity.get('search_abi') != ABI
        or identity.get('accumulator_abi') != ACC_ABI or r.get('algorithm') != ALGORITHM or r.get('native_abi') != ABI):
        raise ValueError('unknown accumulator search identity')
    validate_stats(r['cache_stats'], safe_columns)
    # Separate adapter, only after checking the new mechanism and bound model/library.
    normalized_identity = {**identity, 'search_abi': FULL_ABI}
    normalized = {**decision, 'native_identity': normalized_identity,
                  'result': {**r, 'algorithm': FULL_ALGORITHM, 'native_abi': FULL_ABI}}
    audit_native(state, normalized, limits, portable, normalized_identity)
    return r
