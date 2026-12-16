"""Bounded root aspiration around the previous completed E3a iteration."""
import ctypes as ct
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

from .native_history import (HistoryResult,NativeHistorySearcher,ABI as HISTORY_SEARCH_ABI,
                             ALGORITHM as HISTORY_ALGORITHM,audit_history_native,SOURCES as HISTORY_SOURCES)
from .native_terra import FLAGS,digest

ABI='jungle-search-native-acc-history-aspiration-f64-v1'
ASPIRATION_ABI='jungle-aspiration-root-f64-v1'
ALGORITHM='native_iterative_aspiration_pv_tt_acc_history_f64_v1'
STAT_KEYS=('enabled','root_calls','window_calls','fail_highs','fail_lows','researches','fallbacks',
           'full_window_nodes','window_nodes','research_nodes')
SOURCES=(*HISTORY_SOURCES,'engine/native/search_aspiration_f64.h','engine/native/search_aspiration_acc_f64.cpp')


class AspirationStats(ct.Structure):
    _fields_=[(key,ct.c_int64) for key in STAT_KEYS]

    def to_dict(self):
        return {key:getattr(self,key) for key in STAT_KEYS}


def build(root,output,compiler='c++'):
    root,output=Path(root),Path(output); output.mkdir(parents=True,exist_ok=True)
    library=output/'libjungle_aspiration_history_acc_search_f64.so'
    subprocess.run([compiler,*FLAGS,str(root/'engine/native/terra_acc_f64.cpp'),
                    str(root/'engine/native/search_aspiration_acc_f64.cpp'),'-o',str(library)],
                   check=True,capture_output=True,timeout=60)
    return library,dict(sources={p:digest((root/p).read_bytes()) for p in SOURCES},flags=list(FLAGS),
                        library_sha256=digest(library.read_bytes()),
                        compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])


@dataclass(frozen=True)
class AspirationResult(HistoryResult):
    aspiration_stats: dict | None = None

    def to_dict(self):
        return {**super().to_dict(),'algorithm':ALGORITHM,'native_abi':ABI,'aspiration_stats':self.aspiration_stats}


class NativeAspirationSearcher(NativeHistorySearcher):
    abi,result_class=ABI,AspirationResult

    def select_run_symbol(self,history_enabled):
        if not history_enabled: raise ValueError('ASPIRATION comparison retains E3a history')
        return 'jungle_search_run' if self.aspiration_enabled else 'jungle_search_aspiration_plain_run'

    def __init__(self,evaluator,aspiration_enabled=True):
        if type(aspiration_enabled) is not bool: raise ValueError('ASPIRATION switch must be boolean')
        self.aspiration_enabled=aspiration_enabled
        super().__init__(evaluator,history_enabled=True)
        self.lib.jungle_search_aspiration_abi.restype=ct.c_char_p
        self.lib.jungle_search_aspiration_stats_size.restype=ct.c_size_t
        if (self.lib.jungle_search_aspiration_abi().decode()!=ASPIRATION_ABI
                or self.lib.jungle_search_aspiration_stats_size()!=ct.sizeof(AspirationStats)):
            raise ValueError('ASPIRATION ABI or statistics layout differs')
        self.lib.jungle_search_aspiration_last_stats.argtypes=[ct.POINTER(AspirationStats)]
        self.lib.jungle_search_aspiration_last_stats.restype=ct.c_int
        self.identity.update(aspiration_abi=ASPIRATION_ABI,aspiration_enabled=aspiration_enabled)

    def search(self,position,**limits):
        result=super().search(position,**limits); out=AspirationStats()
        if self.lib.jungle_search_aspiration_last_stats(ct.byref(out)): raise ValueError('missing native ASPIRATION statistics')
        stats=out.to_dict(); validate_stats(stats,result.to_dict(),self.aspiration_enabled)
        return replace(result,aspiration_stats=stats)


def validate_stats(stats,result,aspiration_enabled):
    if set(stats)!=set(STAT_KEYS) or any(type(v) is not int or v<0 for v in stats.values()):
        raise ValueError('invalid aspiration statistics')
    failures=stats['fail_highs']+stats['fail_lows']
    completed=len(result['iterations'])
    if (stats['enabled']!=int(aspiration_enabled)
            or stats['full_window_nodes']+stats['window_nodes']!=result['nodes']
            or stats['window_calls']>stats['root_calls'] or failures>stats['window_calls']
            or stats['researches']!=failures or stats['fallbacks']>stats['researches']
            or not completed<=stats['root_calls']-stats['researches']<=completed+1
            or stats['research_nodes']>result['nodes']
            or not stats['researches'] and stats['research_nodes']):
        raise ValueError('aspiration accounting or restoration differs')
    if not aspiration_enabled and any(stats[k] for k in STAT_KEYS if k not in ('enabled','root_calls','full_window_nodes')):
        raise ValueError('disabled aspiration changed search')


def audit_aspiration_native(state,decision,limits,portable,identity,safe_columns):
    r=decision['result']
    if (decision.get('native_identity')!=identity or identity.get('search_abi')!=ABI
            or identity.get('aspiration_abi')!=ASPIRATION_ABI or type(identity.get('aspiration_enabled')) is not bool
            or identity.get('history_enabled') is not True
            or r.get('algorithm')!=ALGORITHM or r.get('native_abi')!=ABI):
        raise ValueError('unknown ASPIRATION search identity')
    validate_stats(r['aspiration_stats'],r,identity['aspiration_enabled'])
    normalized_identity={k:v for k,v in identity.items() if k not in ('aspiration_abi','aspiration_enabled')}
    normalized_identity['search_abi']=HISTORY_SEARCH_ABI
    normalized={**decision,'native_identity':normalized_identity,
                'result':{k:v for k,v in r.items() if k!='aspiration_stats'}}
    normalized['result'].update(algorithm=HISTORY_ALGORITHM,native_abi=HISTORY_SEARCH_ABI)
    audit_history_native(state,normalized,limits,portable,normalized_identity,safe_columns)
    return r
