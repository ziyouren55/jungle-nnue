"""E4b bounded capture quiescence with independently budgeted full den replies."""
import ctypes as ct
from dataclasses import dataclass,replace
import math
from pathlib import Path
import subprocess

from .native_history import (HistoryResult,NativeHistorySearcher,SOURCES as PARENT_SOURCES,validate_stats as history_stats)
from .native_accumulator import validate_stats as cache_stats
from .native_terra import FLAGS,digest
from .native_direct_den import DEN_ABI,Stats as DenStats,validate_stats as validate_den_stats,direct_threat
from .benchmark import require
from .context import observation
from .rules import Position
from .verification import independent_moves,independent_outcome,independent_play

ABI='jungle-search-native-acc-history-exchange-f64-v1'
EXCHANGE_ABI='jungle-exchange-two-capture-two-den-v1'
ALGORITHM='native_iterative_alpha_beta_pv_tt_acc_history_exchange_f64_v1'
KEYS=('checks','triggers','stand_pats','stand_pat_cutoffs','captures','capture_nodes','limit_leaves','extension_nodes')
SOURCES=tuple(p for p in PARENT_SOURCES if p!='engine/native/search_f64.cpp')+('engine/native/search_direct_den_f64.h','engine/native/search_exchange_f64.h','engine/native/search_exchange_f64.cpp','engine/native/search_exchange_acc_f64.cpp')


class Counts(ct.Structure):
    _fields_=[(k,ct.c_int64) for k in KEYS]
    def to_dict(self):return {k:getattr(self,k) for k in KEYS}


class Stats(ct.Structure):
    _fields_=[('enabled',ct.c_int64),('capture_extra',ct.c_int64),('total_extra',ct.c_int64),('totals',Counts),('iterations',Counts*64)]


def build(root,output,compiler='c++'):
    root,output=Path(root),Path(output); output.mkdir(parents=True,exist_ok=True)
    library=output/'libjungle_exchange_history_acc_f64.so'
    subprocess.run([compiler,*FLAGS,str(root/'engine/native/terra_acc_f64.cpp'),
                    str(root/'engine/native/search_exchange_acc_f64.cpp'),'-o',str(library)],
                   check=True,capture_output=True,timeout=60)
    return library,dict(sources={p:digest((root/p).read_bytes()) for p in SOURCES},flags=list(FLAGS),
                        library_sha256=digest(library.read_bytes()),
                        compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])


@dataclass(frozen=True)
class ExchangeResult(HistoryResult):
    den_stats:dict|None=None
    exchange_stats:dict|None=None
    def to_dict(self):return {**super().to_dict(),'algorithm':ALGORITHM,'native_abi':ABI,'den_stats':self.den_stats,'exchange_stats':self.exchange_stats}


class NativeExchangeSearcher(NativeHistorySearcher):
    abi,result_class=ABI,ExchangeResult
    def select_run_symbol(self,history_enabled):
        if not history_enabled:raise ValueError('exchange comparison retains history')
        return 'jungle_search_run' if self.exchange_enabled else 'jungle_search_direct_den_plain_run'

    def __init__(self,evaluator,exchange_enabled=True):
        if type(exchange_enabled) is not bool:raise ValueError('exchange switch must be boolean')
        self.exchange_enabled=exchange_enabled;super().__init__(evaluator,history_enabled=True)
        for prefix,abi,struct in [('direct_den',DEN_ABI,DenStats),('exchange',EXCHANGE_ABI,Stats)]:
            getter=getattr(self.lib,'jungle_search_'+prefix+'_abi');getter.restype=ct.c_char_p
            size=getattr(self.lib,'jungle_search_'+prefix+'_stats_size');size.restype=ct.c_size_t
            if getter().decode()!=abi or size()!=ct.sizeof(struct):raise ValueError('exchange statistics ABI differs')
            fn=getattr(self.lib,'jungle_search_'+prefix+'_last_stats');fn.argtypes=[ct.POINTER(struct)];fn.restype=ct.c_int
        self.identity.update(direct_den_abi=DEN_ABI,den_enabled=True,exchange_abi=EXCHANGE_ABI,exchange_enabled=exchange_enabled)

    def search(self,position,**limits):
        result=super().search(position,**limits);den=DenStats();ex=Stats()
        if self.lib.jungle_search_direct_den_last_stats(ct.byref(den)) or self.lib.jungle_search_exchange_last_stats(ct.byref(ex)):raise ValueError('missing exchange statistics')
        ds=dict(enabled=den.enabled,extra=den.extra,totals=den.totals.to_dict(),iterations=[v.to_dict() for v in den.iterations[:result.completed_depth]])
        es=dict(enabled=ex.enabled,capture_extra=ex.capture_extra,total_extra=ex.total_extra,totals=ex.totals.to_dict(),iterations=[v.to_dict() for v in ex.iterations[:result.completed_depth]])
        iterations=tuple({**row,'extension_triggers':c['triggers'],'extension_nodes':c['nodes'],'extension_limit_leaves':c['limit_leaves']} for row,c in zip(result.iterations,ds['iterations']))
        result=replace(result,den_extension_plies=2,extension_triggers=den.totals.triggers,extension_nodes=den.totals.nodes,extension_limit_leaves=den.totals.limit_leaves,iterations=iterations,den_stats=ds,exchange_stats=es)
        validate_den_stats(ds,result.to_dict(),True);validate_stats(es,result.to_dict(),self.exchange_enabled);return result


def validate_stats(s,r,enabled):
    require(set(s)=={'enabled','capture_extra','total_extra','totals','iterations'} and s['enabled']==int(enabled)
            and s['capture_extra']==(2 if enabled else 0) and s['total_extra']==(4 if enabled else 2)
            and len(s['iterations'])==r['completed_depth'],'exchange contract')
    for c,row in [(s['totals'],r),*zip(s['iterations'],r['iterations'])]:
        require(set(c)==set(KEYS) and all(type(v)is int and v>=0 for v in c.values()),'exchange count type')
        require(c['stand_pat_cutoffs']<=c['stand_pats']==c['triggers']<=c['checks']<=row['evaluations']
                and c['triggers']+c['limit_leaves']<=c['checks'] and c['captures']<=c['capture_nodes']<=c['extension_nodes']<=row['nodes'],'exchange accounting')
        if not enabled:require(not any(c.values()),'disabled exchange statistics')
    require(all(sum(c[k] for c in s['iterations'])<=s['totals'][k] for k in KEYS),'exchange completed accounting')


def line_audit(state,row,enabled,portable):
    depth=row['depth'];den=2;capture=2 if enabled else 0;remaining=min(4 if enabled else 2,64-depth)
    leaf=state;n=len(row['pv'])
    require(row['pv'] and n<=depth+remaining and row['move']==row['pv'][0],'exchange PV length')
    for i,move in enumerate(row['pv']):
        if i>=depth:
            require(remaining>0,'exchange overall allowance')
            if direct_threat(leaf):
                require(den>0,'exchange den allowance');den-=1
            else:
                require(enabled and capture>0 and leaf['board'][move[1]]!=0,'exchange extends without capture');capture-=1
            remaining-=1
        leaf=independent_play(leaf,move)
    end=independent_outcome(leaf)
    if end:value=0. if not end['winner'] else (10000-n)*end['winner']*leaf['side']
    else:
        require(n>=depth,'exchange PV stops before ordinary horizon')
        require(not (remaining and den and direct_threat(leaf)),'exchange omits forced full replies')
        w,l,_=portable.predict(observation(Position.from_dict(leaf),check_terminal=False));value=w-l
    error=abs(row['value']-(-1)**n*value);require(error<=1e-6,'exchange portable PV score');return error


def audit_exchange_native(state,decision,limits,portable,identity,safe_columns):
    r=decision['result']; depth=r['completed_depth']; enabled=identity.get('exchange_enabled')
    require(decision.get('native_identity')==identity and identity.get('search_abi')==ABI
            and identity.get('direct_den_abi')==DEN_ABI and identity.get('den_enabled') is True
            and identity.get('exchange_abi')==EXCHANGE_ABI and type(enabled) is bool
            and identity.get('history_enabled') is True and r.get('algorithm')==ALGORITHM
            and r.get('native_abi')==ABI and r.get('root_restored') is True,'direct-den identity')
    validate_den_stats(r['den_stats'],r,True);validate_stats(r['exchange_stats'],r,enabled); cache_stats(r['cache_stats'],safe_columns); history_stats(r['history_stats'],r,True)
    require(r['den_extension_plies']==2,'direct-den allowance differs')
    require(0<depth<=limits.get('max_depth',64) and 0<r['nodes']<=limits.get('max_nodes',2000000),'direct-den budget')
    require(0<=r['seconds']<=decision['elapsed']<30 and 0<=r['evaluations']<=r['nodes'],'direct-den timing')
    require(r['max_reached_depth']<=64 and r['tt_capacity']==limits.get('tt_capacity',50000)
            and r['tt_entries']<=r['tt_capacity'] and r['hint_entries']<=(r['tt_capacity'] or 50000),'direct-den resources')
    reason=r['stop_reason']; require(reason in ('time_budget','node_budget','max_depth','proven_win','proven_loss'),'direct-den stop')
    if reason=='time_budget':require('time_limit' in limits and r['seconds']>=limits['time_limit'],'direct-den early time stop')
    if reason=='node_budget':require(r['nodes']==limits.get('max_nodes',2000000),'direct-den early node stop')
    if reason=='max_depth':require(depth==limits.get('max_depth',64),'direct-den early depth stop')
    if enabled:require(not reason.startswith('proven_'),'heuristic exchange cannot claim proof stop')
    if reason.startswith('proven_'):
        sign=1 if reason=='proven_win' else -1; require(sign*r['value']==10000-len(r['pv']),'direct-den mate distance')
    count=0
    for i,row in enumerate(r['iterations'],1):
        count+=row['nodes']
        require(row['depth']==i and row['nodes']>0 and row['cumulative_nodes']==count<=r['nodes']
                and math.isfinite(row['value']),'direct-den iteration')
        line_audit(state,row,enabled,portable)
    require(all(r[k]==r['iterations'][-1][k] for k in ('value','pv','move')),'direct-den unpublished result')
    return r
