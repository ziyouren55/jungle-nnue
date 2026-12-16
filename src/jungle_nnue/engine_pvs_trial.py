"""E3c PVS against frozen E3a, with history kept enabled in both arms."""
import sys
import time

from .engine.native_accumulator import ACC_ABI
from .engine.native_history import ABI as PARENT_ABI,HISTORY_ABI,NativeHistorySearcher,audit_history_native
from .engine.native_pvs import ABI,PVS_ABI,NativePvsSearcher,audit_pvs_native,build
from .engine.native_search import NativeRules
from .engine.native_terra import NativeEvaluator,digest
from .engine_history_trial import HistoryTrial,ROOT,read,write,require
from .pikafish_transfer.relation_inference import RelationCPU

CONFIG=ROOT/'configs/experiments/engine-search/e3c.json'


class PvsPair:
    def __init__(self,parent,candidate,off):
        self.arms={'history-native':parent,'pvs-native':candidate}
        self.off=off; self.identity=candidate.identity

    def search(self,position,**limits):
        return self.arms['pvs-native'].search(position,**limits)


class PvsTrial(HistoryTrial):
    protocol_path='docs/experiments/engine-search-v1/e3c.md'
    off_arm='pvs-off'
    off_stat='pvs_stats'
    label='E3c PVS'
    ordering_label='pvs'

    def __init__(self,config=CONFIG):
        super().__init__(config)
        self.ARMS=('history-native','pvs-native')
        self.worker_module='jungle_nnue.engine_pvs_trial'
        self.SOURCES=(*self.SOURCES,'engine/native/search_pvs_f64.h','engine/native/search_pvs_acc_f64.cpp',
                      'src/jungle_nnue/engine/native_pvs.py','src/jungle_nnue/engine_pvs_trial.py')

    def build_library(self):
        return build(ROOT,self.BASE/'build')

    def make_rules(self,protocol):
        return NativeRules(ROOT/protocol['library']['path'],expected_abi=ABI)

    def augment_protocol(self,protocol,lease):
        parent=read(self.PARENT/'summary.json')
        require(parent['status']=='completed' and parent['stats']['speed_screen'],'E3a parent is not accepted')
        protocol['pvs']=dict(window='nextafter(alpha,+infinity)',research='alpha < probe < beta',
                             depth_reduction=0,retains_history=True,reset='each root',
                             cutoff='probe >= beta; no full re-search',fallback='full window if no strict adjacent upper')
        return protocol

    def expected_identity(self,protocol,name,native=True,pvs_enabled=True):
        ref=protocol['models'][name]
        mask=bytes(int(j not in protocol['unsafe_columns'][name]) for j in range(512))
        result=dict(abi='jungle-terra-native-f64-v1',source_sha256=ref['source']['sha256'],
                    artifact_sha256=ref['artifact']['sha256'],accumulator_abi=ACC_ABI,column_mask_sha256=digest(mask),
                    search_abi=ABI if native else PARENT_ABI,history_abi=HISTORY_ABI,history_enabled=True,
                    library_sha256=protocol['library' if native else 'baseline_library']['sha256'])
        if native:result.update(pvs_abi=PVS_ABI,pvs_enabled=pvs_enabled)
        return result

    def load(self,protocol):
        start=time.perf_counter(); models,searchers,portable={},{},{}
        for name,ref in protocol['models'].items():
            parent=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/protocol['baseline_library']['path'],
                                   ref['source']['sha256'],ref['artifact']['sha256'])
            candidate=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/protocol['library']['path'],
                                      ref['source']['sha256'],ref['artifact']['sha256'])
            pair=PvsPair(NativeHistorySearcher(parent),NativePvsSearcher(candidate),NativePvsSearcher(candidate,False))
            require(pair.identity==self.expected_identity(protocol,name),'PVS candidate identity differs')
            require(pair.arms[self.ARMS[0]].identity==self.expected_identity(protocol,name,False),'E3a parent identity differs')
            require(pair.off.identity==self.expected_identity(protocol,name,pvs_enabled=False),'PVS-off identity differs')
            models[name]=parent; searchers[name]=pair; portable[name]=RelationCPU(read(ROOT/ref['source']['path']))
        return models,searchers,portable,time.perf_counter()-start

    def audit_decision(self,state,decision,limits,portable,protocol,name='M1'):
        arm=decision['arm']; safe=512-len(protocol['unsafe_columns'][name])
        if arm==self.ARMS[0]:
            return audit_history_native(state,decision,limits,portable,self.expected_identity(protocol,name,False),safe)
        require(arm in (self.ARMS[1],self.off_arm),'unknown E3c arm')
        identity=self.expected_identity(protocol,name,pvs_enabled=arm!=self.off_arm)
        return audit_pvs_native(state,decision,limits,portable,identity,safe)

    def summarize(self,rows):
        result=super().summarize(rows)
        for profile in self.CFG['profiles']:
            samples=[d['result']['pvs_stats'] for row in rows for d in row['data'] if d['arm']==self.ARMS[1] and d['profile']==profile]
            totals={key:sum(s[key] for s in samples) for key in samples[0] if key!='enabled'}
            result[profile]['pvs_totals']=totals
            result[profile]['pvs_research_fraction']=totals['researches']/totals['scout_calls'] if totals['scout_calls'] else None
            nodes=totals['full_window_nodes']+totals['scout_window_nodes']
            result[profile]['pvs_research_node_fraction']=totals['research_nodes']/nodes if nodes else None
        return result


if __name__=='__main__':
    trial=PvsTrial(); action=sys.argv[1]
    if action=='worker':trial.worker()
    elif action=='run':trial.run()
    elif action=='verify':trial.verify()
    elif action=='pause':trial.BASE.mkdir(parents=True,exist_ok=True); (trial.BASE/'STOP').touch()
    elif action=='status':
        if (trial.BASE/'status.json').exists():
            s=read(trial.BASE/'status.json'); print(s['state'],s['progress'],'used',round(s['used']))
    else:raise SystemExit('run | verify | status | pause | worker')
