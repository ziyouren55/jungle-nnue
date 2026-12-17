"""Exact int8 board storage for complete TT keys; Float64 scores remain unchanged."""
import ctypes as ct
from .native_tt_hash import NativeTTHashSearcher, audit_tt_hash

COMPACT_ABI = 'jungle-tt-full-key-i8-board-f64-v1'


class NativeCompactSearcher(NativeTTHashSearcher):
    def __init__(self,evaluator):
        super().__init__(evaluator)
        try:
            function=self.lib.jungle_search_tt_compact_abi
        except AttributeError as exc:
            raise ValueError('compact TT identity is missing') from exc
        function.restype=ct.c_char_p
        if function()!=COMPACT_ABI.encode():raise ValueError('compact TT ABI differs')
        self.lib.jungle_search_tt_compact_key_size.restype=ct.c_size_t
        self.key_bytes=self.lib.jungle_search_tt_compact_key_size()
        if self.key_bytes!=96:raise ValueError('unexpected compact TT key layout')
        self.identity['tt_compact_abi']=COMPACT_ABI


def audit_compact(state,decision,limits,portable,identity,safe_columns):
    if identity.get('tt_compact_abi')!=COMPACT_ABI or decision.get('native_identity')!=identity:
        raise ValueError('compact TT identity differs')
    normalized={k:v for k,v in identity.items() if k!='tt_compact_abi'}
    return audit_tt_hash(state,{**decision,'native_identity':normalized},limits,portable,normalized,safe_columns)
