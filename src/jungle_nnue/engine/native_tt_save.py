"""Single-probe TT saving with full-key equality and the original FIFO order."""
import ctypes as ct
from .native_tt_hash import NativeTTHashSearcher, audit_tt_hash

SAVE_ABI='jungle-tt-save-try-emplace-fifo-f64-v1'


class NativeSaveSearcher(NativeTTHashSearcher):
    def __init__(self,evaluator):
        super().__init__(evaluator)
        try: function=self.lib.jungle_search_tt_save_abi
        except AttributeError as exc:raise ValueError('TT save identity is missing') from exc
        function.restype=ct.c_char_p
        if function()!=SAVE_ABI.encode():raise ValueError('TT save ABI differs')
        self.identity['tt_save_abi']=SAVE_ABI


def audit_save(state,decision,limits,portable,identity,safe_columns):
    if identity.get('tt_save_abi')!=SAVE_ABI or decision.get('native_identity')!=identity:
        raise ValueError('TT save identity differs')
    normalized={k:v for k,v in identity.items() if k!='tt_save_abi'}
    return audit_tt_hash(state,{**decision,'native_identity':normalized},limits,portable,normalized,safe_columns)
