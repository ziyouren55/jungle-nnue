"""Typed bindings for the experimental LAST and LOCAL accumulator paths."""
import ctypes as ct
from dataclasses import replace

from jungle_nnue.engine import native_direct_den as den, native_history as hist
from jungle_nnue.engine.native_search import NativeSearcher, CPosition
from jungle_nnue.engine.native_terra import Trace
from jungle_nnue.j30_int import native as prior
from jungle_nnue.j30_int.base import ROOT, MODELS, q16, require
from .build import LABELS, PATHS

ABI = 'j30-stack-search-v1'
ACC = 'j30-stack-acc-v1'
TOTAL = ('pushes pops requests full_views delta_views full_rows delta_rows feature_extractions '
         'copy_bytes state_copy_bytes peak_frames restored').split()
VIEW = ('leaf_forward leaf_refresh middle_forward backward ready mirror_boundary cold cost').split()


class Stats(ct.Structure):
    _fields_ = [(k, ct.c_int64) for k in TOTAL] + [('by_view', (ct.c_int64*8)*2)]

    def data(self):
        c = {k: getattr(self, k) for k in TOTAL}
        c['by_view'] = [dict(zip(VIEW, v)) for v in self.by_view]
        for k in VIEW:
            c[k] = sum(v[k] for v in c['by_view'])
        return c


def validate(c, mode, evaluations=None):
    require(mode in PATHS[1:] and set(c) == set(TOTAL+VIEW+['by_view']), 'stats schema')
    require(all(type(c[k]) is int and c[k] >= 0 for k in TOTAL+VIEW), 'negative counters')
    require(len(c['by_view']) == 2 and all(
        set(v) == set(VIEW) and all(type(x) is int and x >= 0 for x in v.values())
        and v['leaf_forward']+v['leaf_refresh']+v['ready'] == c['requests']
        and v['mirror_boundary']+v['cold']+v['cost'] == v['leaf_refresh']
        and v['cold'] <= 1 for v in c['by_view']), 'view counter partition')
    require(all(c[k] == sum(v[k] for v in c['by_view']) for k in VIEW), 'view totals')
    require(c['full_views'] == c['leaf_refresh'] and
            c['delta_views'] == c['leaf_forward']+c['middle_forward']+c['backward'] and
            c['state_copy_bytes'] == (1+c['pushes'])*ct.sizeof(CPosition) and
            1 <= c['peak_frames'] <= min(c['pushes']+1, 401) and
            c['full_rows'] <= 256*c['full_views'] and c['delta_rows'] <= 512*c['delta_views'],
            'work counts')
    if mode == 'LAST':
        require(c['copy_bytes'] == c['middle_forward'] == c['backward'] == c['ready'] == 0
                and c['feature_extractions'] == 2*c['requests'], 'LAST counters')
    else:
        require(c['cost'] == 0 and c['feature_extractions'] == c['full_views']
                and c['copy_bytes'] == 2048*c['delta_views'], 'LOCAL counters')
    if evaluations is not None:
        require(c['requests'] == evaluations and c['restored'] == 1 and c['pushes'] == c['pops'],
                'search evaluation count or restoration')


def bind(lib, mode, diagnostic):
    def fn(name, result, *args):
        f = getattr(lib, name)
        f.argtypes, f.restype = list(args), result
        return f

    v, i, s, c, t = ct.c_void_p, ct.c_int, ct.c_size_t, ct.c_char_p, ct.c_int64
    require(fn('jungle_search_abi', c)().decode() == ABI and
            fn('jungle_terra_acc_abi', c)().decode() == ACC, 'old or unknown ABI')
    require(fn('j30_stack_mode', c)().decode() == mode and
            fn('j30_backend', c)() == b'avx2' and fn('j30_diagnostic', i)() == int(diagnostic),
            'wrong path or backend')
    for name, structure in [('j30_trace', Trace), ('jungle_terra_acc_stats', Stats),
                            ('jungle_search_history_stats', hist.HistoryStats),
                            ('jungle_search_direct_den_stats', den.Stats)]:
        require(fn(name+'_size', s)() == ct.sizeof(structure), 'layout '+name)
    fn('j30_create', v, v, s, v, s, v, s, v, s, i, c, s)
    fn('j30_destroy', None, v)
    fn('jungle_terra_acc_create', v, v, v, i, i, t, t, t, t, i, c, s)
    fn('jungle_terra_acc_push', i, v, v, i, i, t, t, t, t, c, s)
    fn('jungle_terra_acc_pop', i, v, c, s)
    fn('jungle_terra_acc_stats', i, v, v, c, s)
    fn('jungle_terra_acc_destroy', None, v)
    fn('jungle_terra_acc_evaluate', i, v, v, v, c, s)
    for name in ('acc', 'history', 'direct_den'):
        fn('jungle_search_'+name+'_last_stats', i, v)
    if diagnostic:
        fn('j30_raw', i, v, v, s)


class Evaluator(prior.Evaluator):
    def __init__(self, label, mode, pin, entry, diagnostic):
        require(mode in PATHS[1:] and entry['mode'] == mode and entry['diagnostic'] is diagnostic
                and entry['backend'] == 'avx2', 'library identity')
        binary = ROOT/entry['path']
        q16.checked(binary, entry['sha256'])
        self.lib = ct.CDLL(str(binary))
        bind(self.lib, mode, diagnostic)
        arrays = prior.validated(MODELS/label, label, pin)
        args = [item for a in arrays for item in (a.ctypes.data, a.size)]
        err = ct.create_string_buffer(256)
        self.handle = self.lib.j30_create(*args, 1, err, len(err))
        require(self.handle, err.value.decode())
        self.identity = dict(abi=ACC, artifact_sha256=pin, inference_path=mode,
                             library_sha256=entry['sha256'], backend='avx2', diagnostic=diagnostic)


class Stack(prior.Stack):
    def __init__(self, evaluator, position, capacity=401):
        require(evaluator.identity['abi'] == ACC and evaluator.handle, 'closed or foreign evaluator')
        require(type(capacity) is int and 1 <= capacity <= 401, 'stack capacity')
        super().__init__(evaluator, position, capacity)

    def stats(self):
        out, err = Stats(), ct.create_string_buffer(256)
        require(self.handle and self.evaluator.handle and not self.lib.jungle_terra_acc_stats(
            self.handle, ct.byref(out), err, len(err)), err.value.decode())
        c = out.data()
        validate(c, self.evaluator.identity['inference_path'])
        return c


class StackResult(den.DenResult):
    def to_dict(self):
        return dict(super().to_dict(), algorithm='j30_stack_int16_int32_f64', native_abi=ABI)


class Search(NativeSearcher):
    abi = ABI
    result_class = StackResult

    def search(self, position, **limits):
        result = super().search(position, **limits)
        acc, history, ext = Stats(), hist.HistoryStats(), den.Stats()
        require(not (self.lib.jungle_search_acc_last_stats(ct.byref(acc)) or
                     self.lib.jungle_search_history_last_stats(ct.byref(history)) or
                     self.lib.jungle_search_direct_den_last_stats(ct.byref(ext))), 'missing counters')
        c, h = acc.data(), history.to_dict()
        validate(c, self.identity['inference_path'], result.evaluations)
        d = dict(enabled=ext.enabled, extra=ext.extra, totals=ext.totals.to_dict(),
                 iterations=[s.to_dict() for s in ext.iterations[:result.completed_depth]])

        def fields(s):
            return dict(extension_triggers=s['triggers'], extension_nodes=s['nodes'],
                        extension_limit_leaves=s['limit_leaves'])

        r = replace(result, den_extension_plies=ext.extra, cache_stats=c, history_stats=h, den_stats=d,
                    iterations=tuple(dict(i, **fields(s)) for i, s in zip(result.iterations, d['iterations'])),
                    **fields(d['totals']))
        hist.validate_stats(h, r.to_dict(), True)
        den.validate_stats(d, r.to_dict(), True)
        return r


def make(plan, label, mode, variant='speed'):
    require(label in LABELS and mode in PATHS and variant in ('check', 'speed'), 'unknown model or path')
    if mode == 'FULL':
        return prior.make(label, mode, plan['old'], 'avx2-'+variant)
    entry = plan['build']['libs'][mode+'-'+variant]
    return Search(Evaluator(label, mode, plan['old']['pins'][label], entry, variant == 'check'))

