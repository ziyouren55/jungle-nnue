"""Floating-point PVS with adjacent-double scouts, E3a history and exact cache."""
import ctypes as ct
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

from .native_history import (HistoryResult,NativeHistorySearcher,ABI as HISTORY_SEARCH_ABI,
                             ALGORITHM as HISTORY_ALGORITHM,audit_history_native,SOURCES as HISTORY_SOURCES)
from .native_terra import FLAGS,digest

ABI='jungle-search-native-acc-history-pvs-f64-v1'
PVS_ABI='jungle-pvs-nextafter-f64-v1'
ALGORITHM='native_iterative_pvs_pv_tt_acc_history_f64_v1'
STAT_KEYS=('enabled','scout_calls','fail_highs','fail_lows','researches','fallbacks',
           'full_window_nodes','scout_window_nodes','research_nodes')
SOURCES=(*HISTORY_SOURCES,'engine/native/search_pvs_f64.h','engine/native/search_pvs_acc_f64.cpp')


class PvsStats(ct.Structure):
    _fields_=[(key,ct.c_int64) for key in STAT_KEYS]

    def to_dict(self):
        return {key:getattr(self,key) for key in STAT_KEYS}


def build(root,output,compiler='c++'):
    root,output=Path(root),Path(output); output.mkdir(parents=True,exist_ok=True)
    library=output/'libjungle_pvs_history_acc_search_f64.so'
    subprocess.run([compiler,*FLAGS,str(root/'engine/native/terra_acc_f64.cpp'),
                    str(root/'engine/native/search_pvs_acc_f64.cpp'),'-o',str(library)],
                   check=True,capture_output=True,timeout=60)
    return library,dict(sources={p:digest((root/p).read_bytes()) for p in SOURCES},flags=list(FLAGS),
                        library_sha256=digest(library.read_bytes()),
                        compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])


@dataclass(frozen=True)
class PvsResult(HistoryResult):
    pvs_stats: dict | None = None

    def to_dict(self):
        return {**super().to_dict(),'algorithm':ALGORITHM,'native_abi':ABI,'pvs_stats':self.pvs_stats}


class NativePvsSearcher(NativeHistorySearcher):
    abi,result_class=ABI,PvsResult

    def select_run_symbol(self,history_enabled):
        if not history_enabled: raise ValueError('PVS comparison retains E3a history')
        return 'jungle_search_run' if self.pvs_enabled else 'jungle_search_pvs_plain_run'

    def __init__(self,evaluator,pvs_enabled=True):
        if type(pvs_enabled) is not bool: raise ValueError('PVS switch must be boolean')
        self.pvs_enabled=pvs_enabled
        super().__init__(evaluator,history_enabled=True)
        self.lib.jungle_search_pvs_abi.restype=ct.c_char_p
        self.lib.jungle_search_pvs_stats_size.restype=ct.c_size_t
        if (self.lib.jungle_search_pvs_abi().decode()!=PVS_ABI
                or self.lib.jungle_search_pvs_stats_size()!=ct.sizeof(PvsStats)):
            raise ValueError('PVS ABI or statistics layout differs')
        self.lib.jungle_search_pvs_last_stats.argtypes=[ct.POINTER(PvsStats)]
        self.lib.jungle_search_pvs_last_stats.restype=ct.c_int
        self.identity.update(pvs_abi=PVS_ABI,pvs_enabled=pvs_enabled)

    def search(self,position,**limits):
        result=super().search(position,**limits); out=PvsStats()
        if self.lib.jungle_search_pvs_last_stats(ct.byref(out)): raise ValueError('missing native PVS statistics')
        stats=out.to_dict(); validate_stats(stats,result.to_dict(),self.pvs_enabled)
        return replace(result,pvs_stats=stats)


def validate_stats(stats,result,pvs_enabled):
    if set(stats)!=set(STAT_KEYS) or any(type(v) is not int or v<0 for v in stats.values()):
        raise ValueError('invalid PVS statistics')
    if (stats['enabled']!=int(pvs_enabled)
            or stats['full_window_nodes']+stats['scout_window_nodes']!=result['nodes']
            or stats['scout_calls']>result['nodes']
            or stats['fail_highs']+stats['fail_lows']>stats['scout_calls']
            or stats['researches']>stats['fail_highs'] or stats['research_nodes']>result['nodes']
            or not stats['researches'] and stats['research_nodes']):
        raise ValueError('PVS accounting or restoration differs')
    if not pvs_enabled and any(stats[k] for k in STAT_KEYS if k not in ('enabled','full_window_nodes')):
        raise ValueError('disabled PVS changed search')


def audit_pvs_native(state,decision,limits,portable,identity,safe_columns):
    r=decision['result']
    if (decision.get('native_identity')!=identity or identity.get('search_abi')!=ABI
            or identity.get('pvs_abi')!=PVS_ABI or type(identity.get('pvs_enabled')) is not bool
            or identity.get('history_enabled') is not True
            or r.get('algorithm')!=ALGORITHM or r.get('native_abi')!=ABI):
        raise ValueError('unknown PVS search identity')
    validate_stats(r['pvs_stats'],r,identity['pvs_enabled'])
    normalized_identity={k:v for k,v in identity.items() if k not in ('pvs_abi','pvs_enabled')}
    normalized_identity['search_abi']=HISTORY_SEARCH_ABI
    normalized={**decision,'native_identity':normalized_identity,
                'result':{k:v for k,v in r.items() if k!='pvs_stats'}}
    normalized['result'].update(algorithm=HISTORY_ALGORITHM,native_abi=HISTORY_SEARCH_ABI)
    audit_history_native(state,normalized,limits,portable,normalized_identity,safe_columns)
    return r
