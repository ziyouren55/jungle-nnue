"""E4a: at most two real replies at direct-den leaves, no stand-pat or move filter."""
import ctypes as ct
from dataclasses import dataclass,replace
import math
from pathlib import Path
import subprocess

from .native_history import (HistoryResult,NativeHistorySearcher,SOURCES as PARENT_SOURCES,validate_stats as history_stats)
from .native_accumulator import validate_stats as cache_stats
from .native_terra import FLAGS,digest
from .benchmark import require
from .context import observation
from .rules import Position
from .verification import independent_moves,independent_outcome,independent_play

ABI='jungle-search-native-acc-history-direct-den-f64-v1'
DEN_ABI='jungle-direct-den-two-ply-v1'
ALGORITHM='native_iterative_alpha_beta_pv_tt_acc_history_direct_den_f64_v1'
KEYS=('checks','triggers','own_threats','opponent_threats','nodes','limit_leaves')
SOURCES=(*PARENT_SOURCES,'engine/native/search_direct_den_f64.h','engine/native/search_direct_den_acc_f64.cpp')


class Counts(ct.Structure):
    _fields_=[(k,ct.c_int64) for k in KEYS]
    def to_dict(self):return {k:getattr(self,k) for k in KEYS}


class Stats(ct.Structure):
    _fields_=[('enabled',ct.c_int64),('extra',ct.c_int64),('totals',Counts),('iterations',Counts*64)]


def build(root,output,compiler='c++'):
    root,output=Path(root),Path(output); output.mkdir(parents=True,exist_ok=True)
    library=output/'libjungle_direct_den_history_acc_f64.so'
    subprocess.run([compiler,*FLAGS,str(root/'engine/native/terra_acc_f64.cpp'),
                    str(root/'engine/native/search_direct_den_acc_f64.cpp'),'-o',str(library)],
                   check=True,capture_output=True,timeout=60)
    return library,dict(sources={p:digest((root/p).read_bytes()) for p in SOURCES},flags=list(FLAGS),
                        library_sha256=digest(library.read_bytes()),
                        compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])


@dataclass(frozen=True)
class DenResult(HistoryResult):
    den_stats:dict|None=None
    def to_dict(self):return {**super().to_dict(),'algorithm':ALGORITHM,'native_abi':ABI,'den_stats':self.den_stats}


class NativeDenSearcher(NativeHistorySearcher):
    abi,result_class=ABI,DenResult
    def select_run_symbol(self,history_enabled):
        if not history_enabled:raise ValueError('direct-den comparison retains history')
        return 'jungle_search_run' if self.den_enabled else 'jungle_search_direct_den_plain_run'

    def __init__(self,evaluator,den_enabled=True):
        if type(den_enabled) is not bool:raise ValueError('direct-den switch must be boolean')
        self.den_enabled=den_enabled; super().__init__(evaluator,history_enabled=True)
        self.lib.jungle_search_direct_den_abi.restype=ct.c_char_p
        self.lib.jungle_search_direct_den_stats_size.restype=ct.c_size_t
        if self.lib.jungle_search_direct_den_abi().decode()!=DEN_ABI or self.lib.jungle_search_direct_den_stats_size()!=ct.sizeof(Stats):
            raise ValueError('direct-den ABI or statistics layout differs')
        self.lib.jungle_search_direct_den_last_stats.argtypes=[ct.POINTER(Stats)]
        self.lib.jungle_search_direct_den_last_stats.restype=ct.c_int
        self.identity.update(direct_den_abi=DEN_ABI,den_enabled=den_enabled)

    def search(self,position,**limits):
        result=super().search(position,**limits); out=Stats()
        if self.lib.jungle_search_direct_den_last_stats(ct.byref(out)):raise ValueError('missing direct-den statistics')
        stats=dict(enabled=out.enabled,extra=out.extra,totals=out.totals.to_dict(),
                   iterations=[v.to_dict() for v in out.iterations[:result.completed_depth]])
        iterations=tuple({**row,'extension_triggers':counts['triggers'],'extension_nodes':counts['nodes'],
                          'extension_limit_leaves':counts['limit_leaves']} for row,counts in zip(result.iterations,stats['iterations']))
        result=replace(result,den_extension_plies=out.extra,extension_triggers=out.totals.triggers,
                       extension_nodes=out.totals.nodes,extension_limit_leaves=out.totals.limit_leaves,
                       iterations=iterations,den_stats=stats)
        validate_stats(stats,result.to_dict(),self.den_enabled); return result


def validate_stats(s,r,enabled):
    require(set(s)=={'enabled','extra','totals','iterations'} and s['enabled']==int(enabled)
            and s['extra']==(2 if enabled else 0) and len(s['iterations'])==r['completed_depth'],'direct-den contract')
    for counts,row in [(s['totals'],r),*zip(s['iterations'],r['iterations'])]:
        require(set(counts)==set(KEYS) and all(type(v) is int and v>=0 for v in counts.values()),'direct-den count type')
        c=counts
        require(c['nodes']<=row['nodes'] and c['limit_leaves']<=row['evaluations']
                and c['checks']<=row['nodes'] and max(c['own_threats'],c['opponent_threats'])<=c['checks']
                and c['triggers']+c['limit_leaves']<=c['own_threats']+c['opponent_threats']<=2*(c['triggers']+c['limit_leaves']),
                'direct-den accounting')
        require(c['checks']==c['triggers']+row['evaluations'] if enabled else not any(c.values()),'direct-den leaf accounting')
        require((row['extension_triggers'],row['extension_nodes'],row['extension_limit_leaves'])==
                (c['triggers'],c['nodes'],c['limit_leaves']),'direct-den published counters')
    require(all(sum(c[k] for c in s['iterations'])<=s['totals'][k] for k in KEYS),'direct-den completed accounting')


def direct_threat(state):
    """Independent legal-move predicate, including both sides' immediate den moves."""
    for side in (state['side'],-state['side']):
        p={**state,'side':side}; target=3 if side>0 else 59
        if any(dst==target for src,dst in independent_moves(p)):return True
    return False


def line_audit(state,row,extra,portable):
    depth=row['depth']; allowance=min(extra,64-depth); leaf=state; n=len(row['pv'])
    require(row['pv'] and n<=depth+allowance and row['move']==row['pv'][0],'direct-den PV length')
    for i,move in enumerate(row['pv']):
        if i>=depth:require(direct_threat(leaf),'direct-den PV extends an unthreatened leaf')
        leaf=independent_play(leaf,move)
    end=independent_outcome(leaf)
    if end:
        value=0. if not end['winner'] else (10000-n)*end['winner']*leaf['side']
    else:
        require(n>=depth and (n==depth+allowance or not direct_threat(leaf)),'direct-den PV stops prematurely')
        w,l,_=portable.predict(observation(Position.from_dict(leaf),check_terminal=False)); value=w-l
    error=abs(row['value']-(-1)**n*value); require(error<=1e-6,'direct-den portable PV score')
    return error


def audit_den_native(state,decision,limits,portable,identity,safe_columns):
    r=decision['result']; depth=r['completed_depth']; enabled=identity.get('den_enabled')
    require(decision.get('native_identity')==identity and identity.get('search_abi')==ABI
            and identity.get('direct_den_abi')==DEN_ABI and type(enabled) is bool
            and identity.get('history_enabled') is True and r.get('algorithm')==ALGORITHM
            and r.get('native_abi')==ABI and r.get('root_restored') is True,'direct-den identity')
    validate_stats(r['den_stats'],r,enabled); cache_stats(r['cache_stats'],safe_columns); history_stats(r['history_stats'],r,True)
    require(r['den_extension_plies']==(2 if enabled else 0),'direct-den allowance differs')
    require(0<depth<=limits.get('max_depth',64) and 0<r['nodes']<=limits.get('max_nodes',2000000),'direct-den budget')
    require(0<=r['seconds']<=decision['elapsed']<30 and 0<=r['evaluations']<=r['nodes'],'direct-den timing')
    require(r['max_reached_depth']<=64 and r['tt_capacity']==limits.get('tt_capacity',50000)
            and r['tt_entries']<=r['tt_capacity'] and r['hint_entries']<=(r['tt_capacity'] or 50000),'direct-den resources')
    reason=r['stop_reason']; require(reason in ('time_budget','node_budget','max_depth','proven_win','proven_loss'),'direct-den stop')
    if reason=='time_budget':require('time_limit' in limits and r['seconds']>=limits['time_limit'],'direct-den early time stop')
    if reason=='node_budget':require(r['nodes']==limits.get('max_nodes',2000000),'direct-den early node stop')
    if reason=='max_depth':require(depth==limits.get('max_depth',64),'direct-den early depth stop')
    if reason.startswith('proven_'):
        sign=1 if reason=='proven_win' else -1; require(sign*r['value']==10000-len(r['pv']),'direct-den mate distance')
    count=0
    for i,row in enumerate(r['iterations'],1):
        count+=row['nodes']
        require(row['depth']==i and row['nodes']>0 and row['cumulative_nodes']==count<=r['nodes']
                and math.isfinite(row['value']),'direct-den iteration')
        line_audit(state,row,r['den_extension_plies'],portable)
    require(all(r[k]==r['iterations'][-1][k] for k in ('value','pv','move')),'direct-den unpublished result')
    return r
