"""Depth-priority eviction, exact full-key lookup and original hint FIFO."""
import ctypes as ct
from .native_tt_hash import NativeTTHashSearcher, audit_tt_hash

PRIORITY_ABI='jungle-tt-priority-depth-fifo-f64-v1'
KEYS=('admitted','rejected','evicted','queued','max_admitted_depth')


class Stats(ct.Structure):
    _fields_=[(k,ct.c_int64) for k in KEYS]


class NativePrioritySearcher(NativeTTHashSearcher):
    def __init__(self,evaluator):
        super().__init__(evaluator)
        try: function=self.lib.jungle_search_tt_priority_abi
        except AttributeError as exc:raise ValueError('TT priority identity is missing') from exc
        function.restype=ct.c_char_p
        self.lib.jungle_search_tt_priority_stats_size.restype=ct.c_size_t
        if function()!=PRIORITY_ABI.encode() or self.lib.jungle_search_tt_priority_stats_size()!=ct.sizeof(Stats):
            raise ValueError('TT priority ABI differs')
        self.lib.jungle_search_tt_priority_last.argtypes=[ct.POINTER(Stats)]
        self.lib.jungle_search_tt_priority_last.restype=ct.c_int
        self.identity['tt_priority_abi']=PRIORITY_ABI

    def policy_stats(self):
        stats=Stats()
        if self.lib.jungle_search_tt_priority_last(ct.byref(stats)):raise ValueError('TT priority stats missing')
        return {k:getattr(stats,k) for k in KEYS}


def audit_priority(state,decision,limits,portable,identity,safe_columns):
    stats=decision.get('policy_stats')
    if identity.get('tt_priority_abi')!=PRIORITY_ABI or decision.get('native_identity')!=identity:
        raise ValueError('TT priority identity differs')
    if (not isinstance(stats,dict) or set(stats)!=set(KEYS) or any(type(v) is not int or v<0 for v in stats.values())
            or stats['queued']!=decision['result']['tt_entries']
            or stats['admitted']-stats['evicted']!=stats['queued']):
        raise ValueError('TT priority accounting differs')
    normalized={k:v for k,v in identity.items() if k!='tt_priority_abi'}
    return audit_tt_hash(state,{**decision,'native_identity':normalized},limits,portable,normalized,safe_columns)
