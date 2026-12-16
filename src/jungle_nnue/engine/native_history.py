"""Root-local quiet history on the unchanged exact Float64 accumulator."""
import ctypes as ct
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

from .native_accumulator import (AccResult, NativeAccSearcher, ABI as ACC_SEARCH_ABI,
                                 ALGORITHM as ACC_ALGORITHM, audit_acc_native)
from .native_accumulator import SOURCES as ACC_SOURCES
from .native_terra import FLAGS, digest

ABI = 'jungle-search-native-acc-history-f64-v1'
HISTORY_ABI = 'jungle-history-quiet-piece-to-v1'
ALGORITHM = 'native_iterative_alpha_beta_pv_tt_acc_history_f64_v1'
STAT_KEYS = ('enabled','ordered_nodes','scored_quiets','nonzero_quiets','rewards','penalties',
             'beta_cutoffs','first_move_cutoffs','cutoff_index_sum','max_abs_score')
SOURCES = (*ACC_SOURCES,'engine/native/search_history_f64.h','engine/native/search_history_acc_f64.cpp')


class HistoryStats(ct.Structure):
    _fields_ = [(key,ct.c_int64) for key in STAT_KEYS]

    def to_dict(self):
        return {key:getattr(self,key) for key in STAT_KEYS}


def build(root, output, compiler='c++'):
    root,output=Path(root),Path(output); output.mkdir(parents=True,exist_ok=True)
    library=output/'libjungle_history_acc_search_f64.so'
    subprocess.run([compiler,*FLAGS,str(root/'engine/native/terra_acc_f64.cpp'),
                    str(root/'engine/native/search_history_acc_f64.cpp'),'-o',str(library)],
                   check=True,capture_output=True,timeout=60)
    return library,dict(sources={p:digest((root/p).read_bytes()) for p in SOURCES},flags=list(FLAGS),
                        library_sha256=digest(library.read_bytes()),
                        compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])


@dataclass(frozen=True)
class HistoryResult(AccResult):
    history_stats: dict | None = None

    def to_dict(self):
        return {**super().to_dict(),'algorithm':ALGORITHM,'native_abi':ABI,'history_stats':self.history_stats}


class NativeHistorySearcher(NativeAccSearcher):
    abi,result_class=ABI,HistoryResult

    def select_run_symbol(self,history_enabled):
        return 'jungle_search_run' if history_enabled else 'jungle_search_history_plain_run'

    def __init__(self,evaluator,history_enabled=True):
        if type(history_enabled) is not bool:
            raise ValueError('history switch must be boolean')
        self.history_enabled=history_enabled
        self.run_symbol=self.select_run_symbol(history_enabled)
        super().__init__(evaluator)
        self.lib.jungle_search_history_abi.restype=ct.c_char_p
        self.lib.jungle_search_history_stats_size.restype=ct.c_size_t
        if (self.lib.jungle_search_history_abi().decode()!=HISTORY_ABI
                or self.lib.jungle_search_history_stats_size()!=ct.sizeof(HistoryStats)):
            raise ValueError('history ABI or statistics layout differs')
        self.lib.jungle_search_history_last_stats.argtypes=[ct.POINTER(HistoryStats)]
        self.lib.jungle_search_history_last_stats.restype=ct.c_int
        self.identity.update(history_abi=HISTORY_ABI,history_enabled=history_enabled)

    def search(self,position,**limits):
        result=super().search(position,**limits); out=HistoryStats()
        if self.lib.jungle_search_history_last_stats(ct.byref(out)):
            raise ValueError('missing native history statistics')
        stats=out.to_dict()
        validate_stats(stats,result.to_dict(),self.history_enabled)
        return replace(result,history_stats=stats)


def validate_stats(stats,result,history_enabled):
    if set(stats)!=set(STAT_KEYS) or any(type(v) is not int or v<0 for v in stats.values()):
        raise ValueError('invalid history statistics')
    enabled=int(history_enabled and result['use_ordering'])
    if (stats['enabled']!=enabled or stats['ordered_nodes']>result['nodes']
            or stats['scored_quiets']>64*stats['ordered_nodes']
            or stats['nonzero_quiets']>stats['scored_quiets']
            or stats['rewards']>stats['beta_cutoffs'] or stats['max_abs_score']>16384
            or stats['beta_cutoffs']!=result['beta_cutoffs']
            or stats['first_move_cutoffs']>stats['beta_cutoffs']
            or not stats['beta_cutoffs']<=stats['cutoff_index_sum']<=64*stats['beta_cutoffs']):
        raise ValueError('history accounting or bounds differ')
    if not enabled and any(stats[k] for k in ('ordered_nodes','scored_quiets','nonzero_quiets',
                                             'rewards','penalties','max_abs_score')):
        raise ValueError('disabled history changed ordering')


def audit_history_native(state,decision,limits,portable,identity,safe_columns):
    r=decision['result']
    if (decision.get('native_identity')!=identity or identity.get('search_abi')!=ABI
            or identity.get('history_abi')!=HISTORY_ABI or type(identity.get('history_enabled')) is not bool
            or r.get('algorithm')!=ALGORITHM or r.get('native_abi')!=ABI):
        raise ValueError('unknown history search identity')
    validate_stats(r['history_stats'],r,identity['history_enabled'])
    normalized_identity={k:v for k,v in identity.items() if k not in ('history_abi','history_enabled')}
    normalized_identity['search_abi']=ACC_SEARCH_ABI
    normalized={**decision,'native_identity':normalized_identity,
                'result':{k:v for k,v in r.items() if k!='history_stats'}}
    normalized['result'].update(algorithm=ACC_ALGORITHM,native_abi=ACC_SEARCH_ABI)
    audit_acc_native(state,normalized,limits,portable,normalized_identity,safe_columns)
    return r
