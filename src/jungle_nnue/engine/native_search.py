"""Opt-in E2a whole-root C++ search; Python remains the independent referee."""
import ctypes as ct
import math
from pathlib import Path
import subprocess
from threading import Event, Thread
import time

from .native_terra import FLAGS, digest
from .optimized_search import OptimizedResult
from .rules import Move, Position, Rules

ABI = 'jungle-search-native-f64-v1'
ALGORITHM = 'native_iterative_alpha_beta_pv_tt_f64_v1'
REASONS = ('max_depth', 'node_budget', 'time_budget', 'cancelled', 'terminal', 'proven_win', 'proven_loss')
VERDICTS = (None, 'den', 'max_plies', 'no_capture', 'no_moves')
SOURCES = ('engine/native/terra_f64.cpp', 'engine/native/search_f64.cpp')


class CMove(ct.Structure):
    _fields_ = [('source', ct.c_int), ('target', ct.c_int)]


class CPosition(ct.Structure):
    _fields_ = [('board', ct.c_int * 63), ('side', ct.c_int),
                ('ply', ct.c_int64), ('nc', ct.c_int64), ('mp', ct.c_int64), ('mn', ct.c_int64)]

    @classmethod
    def from_position(cls, p):
        if not isinstance(p, Position):
            raise ValueError('native search requires a complete Position')
        values = (p.ply, p.no_capture, p.rules.max_plies, p.rules.max_no_capture)
        if any(not 0 <= v < 2**63 for v in values):
            raise ValueError('native counter exceeds int64')
        return cls((ct.c_int * 63)(*p.board), p.side, *values)

    def position(self):
        return Position(tuple(self.board), self.side, self.ply, self.nc, Rules(self.mp, self.mn))


class StateResult(ct.Structure):
    _fields_ = [('position', CPosition), ('count', ct.c_int), ('moves', CMove * 64),
                ('winner', ct.c_int), ('verdict', ct.c_int)]


class Iteration(ct.Structure):
    _fields_ = [('depth', ct.c_int), ('length', ct.c_int), ('pv', CMove * 64),
                ('value', ct.c_double), ('seconds', ct.c_double), ('cumulative_seconds', ct.c_double),
                ('nodes', ct.c_int64), ('evaluations', ct.c_int64), ('cumulative_nodes', ct.c_int64)]


class Result(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ('depth', 'length', 'reason', 'reached', 'iterations', 'restored')] + [
        ('pv', CMove * 64), ('value', ct.c_double), ('seconds', ct.c_double)] + [
        (k, ct.c_int64) for k in ('nodes', 'evaluations', 'beta_cutoffs', 'probes', 'hits', 'cutoffs', 'entries', 'hints')] + [
        ('iteration', Iteration * 64)]


def build(root, output, compiler='c++'):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    library = output / 'libjungle_search_f64.so'
    command = [compiler, *FLAGS, *(str(root / p) for p in SOURCES), '-o', str(library)]
    subprocess.run(command, check=True, capture_output=True, timeout=60)
    receipt = dict(sources={p: digest((root / p).read_bytes()) for p in SOURCES},
                   library_sha256=digest(library.read_bytes()), flags=list(FLAGS),
                   compiler=subprocess.check_output([compiler, '--version'], text=True).splitlines()[0])
    return library, receipt


class NativeRules:
    def __init__(self, library, expected_abi=ABI):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.jungle_search_abi.restype = ct.c_char_p
        if self.lib.jungle_search_abi().decode() != expected_abi:
            raise ValueError('native search ABI differs')
        for name, structure in (('position', CPosition), ('state', StateResult), ('result', Result)):
            function = getattr(self.lib, f'jungle_search_{name}_size')
            function.restype = ct.c_size_t
            if function() != ct.sizeof(structure):
                raise ValueError('native search layout differs')
        self.lib.jungle_search_state.argtypes = [ct.POINTER(CPosition), ct.POINTER(CMove), ct.c_int,
                                                ct.POINTER(StateResult), ct.POINTER(ct.c_int), ct.c_char_p, ct.c_size_t]
        self.lib.jungle_search_state.restype = ct.c_int
        self.lib.jungle_search_paths.argtypes = [ct.POINTER(CPosition), ct.c_int, ct.POINTER(ct.c_uint64), ct.c_char_p, ct.c_size_t]
        self.lib.jungle_search_paths.restype = ct.c_int

    def inspect(self, position, sequence=()):
        p = CPosition.from_position(position)
        sequence = tuple(sequence)
        if len(sequence) > 400 or any(not isinstance(m, Move) for m in sequence):
            raise ValueError('invalid native move sequence')
        ms = (CMove * len(sequence))(*(CMove(m.source, m.target) for m in sequence))
        out, restored, error = StateResult(), ct.c_int(), ct.create_string_buffer(256)
        status = self.lib.jungle_search_state(ct.byref(p), ms, len(ms), ct.byref(out), ct.byref(restored), error, len(error))
        if status:
            raise ValueError(error.value.decode())
        if restored.value != 1 or not 0 <= out.count <= 64 or not 0 <= out.verdict < len(VERDICTS):
            raise ValueError('native state response or rollback differs')
        return dict(position=out.position.position(), moves=tuple(Move(m.source, m.target) for m in out.moves[:out.count]),
                    outcome=None if not out.verdict else dict(winner=out.winner, reason=VERDICTS[out.verdict]), restored=True)

    def paths(self, position, depth):
        if type(depth) is not int or not 0 <= depth <= 4:
            raise ValueError('path depth must be an integer in 0..4')
        p, out, error = CPosition.from_position(position), ct.c_uint64(), ct.create_string_buffer(256)
        if self.lib.jungle_search_paths(ct.byref(p), depth, ct.byref(out), error, len(error)):
            raise ValueError(error.value.decode())
        return out.value


class NativeResult(OptimizedResult):
    def to_dict(self):
        return {**super().to_dict(), 'algorithm': ALGORITHM, 'native_abi': ABI, 'root_restored': True}


class NativeSearcher:
    """One model, one C ABI call per root, no Python callbacks inside the tree."""
    abi = ABI
    reasons = REASONS
    result_class = NativeResult
    run_symbol = 'jungle_search_run'
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.lib = evaluator.lib
        self.lib.jungle_search_abi.restype = ct.c_char_p
        self.lib.jungle_search_result_size.restype = ct.c_size_t
        if self.lib.jungle_search_abi().decode() != self.abi or self.lib.jungle_search_result_size() != ct.sizeof(Result):
            raise ValueError('native search ABI or result layout differs')
        self._run = getattr(self.lib, self.run_symbol)
        self._run.argtypes = [ct.c_void_p, ct.POINTER(CPosition), ct.c_int, ct.c_int64, ct.c_double,
                                              ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.POINTER(Result), ct.c_char_p, ct.c_size_t]
        self._run.restype = ct.c_int
        self.lib.jungle_search_cancel_create.restype = ct.c_void_p
        self.lib.jungle_search_cancel_set.argtypes = [ct.c_void_p]
        self.lib.jungle_search_cancel_destroy.argtypes = [ct.c_void_p]
        self.identity = {**evaluator.identity, 'search_abi': self.abi}

    def search(self, position, *, max_depth=64, max_nodes=2_000_000, time_limit=None, tt_capacity=50_000,
               use_ordering=True, stop_on_forced_loss=True, den_extension_plies=0, cancel=None):
        if type(max_depth) is not int or not 1 <= max_depth <= 64:
            raise ValueError('depth must be an integer in 1..64')
        if type(max_nodes) is not int or not 1 <= max_nodes < 2**63:
            raise ValueError('node budget must be a positive int64')
        if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
            raise ValueError('time limit must be positive and finite')
        if type(tt_capacity) is not int or not 0 <= tt_capacity <= 500_000:
            raise ValueError('table capacity must be an integer in 0..500000')
        if type(use_ordering) is not bool or type(stop_on_forced_loss) is not bool:
            raise ValueError('search switches must be bool')
        if type(den_extension_plies) is not int or den_extension_plies != 0:
            raise ValueError('E2a supports only ordinary full-width search')
        if not self.evaluator.handle:
            raise ValueError('closed native evaluator')
        p, out, error = CPosition.from_position(position), Result(), ct.create_string_buffer(256)
        token, thread, failures, finished = None, None, [], Event()
        if cancel is not None:
            token = self.lib.jungle_search_cancel_create()
            if not token:
                raise MemoryError('native cancellation allocation failed')
            def poll():
                try:
                    while not finished.is_set():
                        if cancel():
                            self.lib.jungle_search_cancel_set(token)
                            return
                        finished.wait(.005)
                except BaseException as exc:
                    failures.append(exc)
                    self.lib.jungle_search_cancel_set(token)
            # Check immediate cancellation before entering C++, then monitor without per-node calls.
            try:
                if cancel():
                    self.lib.jungle_search_cancel_set(token)
                else:
                    thread = Thread(target=poll, daemon=True)
                    thread.start()
            except BaseException:
                self.lib.jungle_search_cancel_destroy(token)
                raise
        try:
            status = self._run(self.evaluator.handle, ct.byref(p), max_depth, max_nodes, time_limit or 0.,
                                                tt_capacity, use_ordering, stop_on_forced_loss, token, ct.byref(out), error, len(error))
        finally:
            finished.set()
            if thread is not None:
                thread.join()
            if token is not None:
                self.lib.jungle_search_cancel_destroy(token)
        if failures:
            raise failures[0]
        if status:
            raise ValueError(error.value.decode())
        if out.restored != 1 or not 0 <= out.depth <= max_depth or not 0 <= out.length <= 64 or out.iterations != out.depth:
            raise ValueError('native result or root rollback differs')
        if not 0 <= out.reason < len(self.reasons):
            raise ValueError('unknown native stopping reason')
        iterations = []
        for it in out.iteration[:out.iterations]:
            if not 1 <= it.length <= 64:
                raise ValueError('invalid native iteration PV')
            pv = [[m.source, m.target] for m in it.pv[:it.length]]
            iterations.append(dict(depth=it.depth, move=pv[0], value=it.value, pv=pv, nodes=it.nodes,
                                   evaluations=it.evaluations, seconds=it.seconds, cumulative_nodes=it.cumulative_nodes,
                                   cumulative_seconds=it.cumulative_seconds, pv_plies=it.length,
                                   extension_triggers=0, extension_nodes=0, extension_limit_leaves=0))
        pv = tuple(Move(m.source, m.target) for m in out.pv[:out.length])
        value = out.value if out.depth or out.reason == 4 else None
        if value is not None and not math.isfinite(value):
            raise ValueError('nonfinite native result')
        return self.result_class(pv[0] if pv else None, value, out.depth, out.nodes, out.evaluations, out.seconds,
                            self.reasons[out.reason], pv, tuple(iterations), out.beta_cutoffs, out.probes, out.hits, out.cutoffs,
                            out.entries, out.hints, out.reached, use_ordering, tt_capacity, 0, 0, 0, 0)


def timed(position, searcher, limits):
    start = time.perf_counter()
    result = searcher.search(position, **limits).to_dict()
    return dict(result=result, elapsed=time.perf_counter()-start, native_identity=searcher.identity)


def audit_native(state, decision, limits, portable, identity):
    from .benchmark import audit, require
    from .optimized_search import ALGORITHM as PYTHON_ALGORITHM
    r = decision['result']
    require(decision.get('native_identity') == identity and identity.get('search_abi') == ABI, 'native search identity differs')
    require(r.get('algorithm') == ALGORITHM and r.get('native_abi') == ABI and r.get('root_restored') is True, 'unknown native search')
    # Only the verified ordinary-search identity is accepted by this separate adapter.
    # The historical verifier continues to reject native and future search mechanisms.
    audit(state, {**decision, 'result': {**r, 'algorithm': PYTHON_ALGORITHM}}, limits, portable)
    return r
