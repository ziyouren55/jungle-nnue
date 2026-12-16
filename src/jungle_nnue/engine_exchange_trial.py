"""E4b exchange extension against frozen E4a, with history kept enabled in both arms."""
import sys
import time

from .engine.native_accumulator import ACC_ABI
from .engine.native_history import HISTORY_ABI
from .engine.native_direct_den import ABI as PARENT_ABI,NativeDenSearcher as ParentSearcher,audit_den_native as audit_parent,DEN_ABI
from .engine.native_exchange import ABI,EXCHANGE_ABI,NativeExchangeSearcher,audit_exchange_native,build,SOURCES
from .engine_simd_trial import SimdTrial
from .engine.native_search import NativeRules
from .engine.native_terra import NativeEvaluator,digest
from .engine_history_trial import HistoryTrial,ROOT,read,write,require
from .pikafish_transfer.relation_inference import RelationCPU
from .engine.rules import Position

CONFIG=ROOT/'configs/experiments/engine-search/e4b.json'


class ExchangePair:
    def __init__(self,parent,candidate,off):
        self.arms={'direct_den-parent':parent,'exchange-native':candidate}
        self.off=off; self.identity=candidate.identity

    def search(self,position,**limits):
        return self.arms['exchange-native'].search(position,**limits)


class ExchangeTrial(HistoryTrial):
    protocol_path='docs/experiments/engine-search-v1/e4b.md'
    off_arm='exchange-off'
    off_stat='exchange_stats'
    gate_failure_status='preflight_screen_failed'
    label='E4b exchange'
    ordering_label='exchange'

    def __init__(self,config=CONFIG):
        super().__init__(config)
        self.ARMS=('direct_den-parent','exchange-native')
        self.worker_module='jungle_nnue.engine_exchange_trial'
        self.SOURCES=tuple(dict.fromkeys((*self.SOURCES,*SOURCES,'src/jungle_nnue/engine/native_direct_den.py','src/jungle_nnue/engine_direct_den_trial.py','src/jungle_nnue/engine/native_exchange.py','src/jungle_nnue/engine_exchange_trial.py','src/jungle_nnue/engine_simd_trial.py','src/jungle_nnue/engine/native_simd.py')))

    prepare=SimdTrial.prepare

    def build_library(self):
        return build(ROOT,self.BASE/'build')

    def make_rules(self,protocol):
        return NativeRules(ROOT/protocol['library']['path'],expected_abi=ABI)

    def augment_protocol(self,protocol,lease):
        parent=read(self.PARENT/'summary.json')
        require(parent['status']=='completed' and parent['stats']['speed_screen'],'E4a parent is not accepted')
        protocol['direct_den']=read(self.PARENT/'protocol.json')['direct_den']
        protocol['exchange']=dict(capture_extra=2,den_extra=2,total_extra=4,path_cap=64,stand_pat=True,proof_stops=False)
        protocol['gate']=dict(no_new_tactical_errors=True,one_ply_M1_improvements_at_least=1,
                              depth3_median_cost_at_most=1.5,depth3_p95_cost_at_most=2.,
                              no_zero_completed_roots=True,kind='tactical benefit and bounded cost; not a speed gate')
        return protocol

    def expected_identity(self,protocol,name,native=True,exchange_enabled=True):
        ref=protocol['models'][name]
        mask=bytes(int(j not in protocol['unsafe_columns'][name]) for j in range(512))
        result=dict(abi='jungle-terra-native-f64-v1',source_sha256=ref['source']['sha256'],
                    artifact_sha256=ref['artifact']['sha256'],accumulator_abi=ACC_ABI,column_mask_sha256=digest(mask),
                    search_abi=ABI if native else PARENT_ABI,history_abi=HISTORY_ABI,history_enabled=True,
                    library_sha256=protocol['library' if native else 'baseline_library']['sha256'])
        result.update(direct_den_abi=DEN_ABI,den_enabled=True)
        if native:result.update(exchange_abi=EXCHANGE_ABI,exchange_enabled=exchange_enabled)
        return result

    def load(self,protocol):
        start=time.perf_counter(); models,searchers,portable={},{},{}
        for name,ref in protocol['models'].items():
            parent=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/protocol['baseline_library']['path'],
                                   ref['source']['sha256'],ref['artifact']['sha256'])
            candidate=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/protocol['library']['path'],
                                      ref['source']['sha256'],ref['artifact']['sha256'])
            pair=ExchangePair(ParentSearcher(parent),NativeExchangeSearcher(candidate),NativeExchangeSearcher(candidate,False))
            require(pair.identity==self.expected_identity(protocol,name),'direct-den candidate identity differs')
            require(pair.arms[self.ARMS[0]].identity==self.expected_identity(protocol,name,False),'E4a parent identity differs')
            require(pair.off.identity==self.expected_identity(protocol,name,exchange_enabled=False),'direct-den-off identity differs')
            models[name]=parent; searchers[name]=pair; portable[name]=RelationCPU(read(ROOT/ref['source']['path']))
        return models,searchers,portable,time.perf_counter()-start

    def audit_decision(self,state,decision,limits,portable,protocol,name='M1'):
        arm=decision['arm']; safe=512-len(protocol['unsafe_columns'][name])
        if arm==self.ARMS[0]:
            return audit_parent(state,decision,limits,portable,self.expected_identity(protocol,name,False),safe)
        require(arm in (self.ARMS[1],self.off_arm),'unknown E4a arm')
        identity=self.expected_identity(protocol,name,exchange_enabled=arm!=self.off_arm)
        return audit_exchange_native(state,decision,limits,portable,identity,safe)

    def compare_depth(self,a,b):
        require(a['completed_depth']>0 and b['completed_depth']>0,'zero completed tactical result')
        return 0.  # Root-value equality is not an E4 acceptance criterion; every PV is independently audited.

    def tactical_summary(self,records,models):
        cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')['tactics']
        scores={name:[0,0] for name in models}; old={name:[0,0] for name in models}; regressions=[]
        for item in records:
            row=cases[item['index']]; a,b=[d['result']['move'] in row['answers'] for d in item['data']]
            bucket=int(item['index']>=18); name=item['model']; old[name][bucket]+=a; scores[name][bucket]+=b
            if a and not b:regressions.append(dict(model=name,index=item['index']))
        return dict(scores=scores,baseline_scores=old,new_errors=regressions,verified_alternates=[])

    def one_ply_summary(self,records):
        cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')['tactics']
        counts={name:dict(parent=0,candidate=0,improved=0,regressed=0) for name in ('H0','M1')}
        for item in records:
            a,b=[d['result']['move'] in cases[item['index']]['answers'] for d in item['data']]
            c=counts[item['model']]; c['parent']+=a; c['candidate']+=b; c['improved']+=not a and b; c['regressed']+=a and not b
        return counts

    def tactics(self,protocol,models,searchers,portable):
        result=super().tactics(protocol,models,searchers,portable); cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')['tactics']
        rows=[]; limits=dict(max_depth=1)
        for name in models:
            for index,row in enumerate(cases):
                p=Position.from_dict(row['position']); data=[]
                for arm in self.ARMS:
                    decision=dict(arm=arm,**self.measure(p,models[name],searchers[name],arm,limits))
                    self.audit_decision(row['position'],decision,limits,portable[name],protocol,name); data.append(decision)
                rows.append(dict(model=name,index=index,data=data))
        result.update(one_ply=rows,one_ply_scores=self.one_ply_summary(rows)); return result

    def measure(self,p,model,searcher,arm,limits):
        decision=super().measure(p,model,searcher,arm,limits)
        if not decision['result']['completed_depth']:
            write(self.BASE/f'zero-completion-{time.time_ns()}.json',dict(position=p.to_dict(),arm=arm,limits=limits,**decision))
        return decision

    def summarize(self,rows):
        result=super().summarize(rows)
        for profile in self.CFG['profiles']:
            samples=[d['result']['den_stats']['totals'] for row in rows for d in row['data'] if d['arm']==self.ARMS[1] and d['profile']==profile]
            result[profile]['den_totals']={key:sum(s[key] for s in samples) for key in samples[0]}
        tactics=read(self.BASE/'rules.json')['results']['tactics']; one=tactics['one_ply_scores']; primary=result['depth3']
        gate=dict(no_new_errors=not tactics['new_errors'] and not any(v['regressed'] for v in one.values()),
                  tactical_benefit=one['M1']['improved']>=1,
                  bounded_cost=primary['paired_median_ratio']<=1.5 and primary['p95_ratio']<=2.,
                  no_zero=all(d['result']['completed_depth']>0 for row in rows for d in row['data']))
        for profile in self.CFG['profiles']:
            samples=[d['result']['exchange_stats']['totals'] for row in rows for d in row['data'] if d['arm']==self.ARMS[1] and d['profile']==profile]
            result[profile]['exchange_totals']={key:sum(v[key] for v in samples) for key in samples[0]}
        result['e4_gate']=gate; result['one_ply_scores']=one; result['speed_screen']=all(gate.values())
        return result

    def verify(self):
        protocol=self.check_protocol(); identity=digest((self.BASE/'protocol.json').read_bytes())
        models,_,portable,_=self.load(protocol); checked=self.load_record(self.BASE/'rules.json',identity)['results']['tactics']
        rows=checked['one_ply']; cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')['tactics']
        require(len(rows)==100 and {(r['model'],r['index']) for r in rows}=={(name,i) for name in models for i in range(50)},'one-ply coverage')
        for row in rows:
            require([d['arm'] for d in row['data']]==list(self.ARMS),'one-ply arms')
            for d in row['data']:self.audit_decision(cases[row['index']]['position'],d,dict(max_depth=1),portable[row['model']],protocol,row['model'])
        require(self.one_ply_summary(rows)==checked['one_ply_scores'],'one-ply scoring')
        super().verify()


if __name__=='__main__':
    trial=ExchangeTrial(); action=sys.argv[1]
    if action=='worker':trial.worker()
    elif action=='run':trial.run()
    elif action=='verify':trial.verify()
    elif action=='pause':trial.BASE.mkdir(parents=True,exist_ok=True); (trial.BASE/'STOP').touch()
    elif action=='status':
        if (trial.BASE/'status.json').exists():
            s=read(trial.BASE/'status.json'); print(s['state'],s['progress'],'used',round(s['used']))
    else:raise SystemExit('run | verify | status | pause | worker')
