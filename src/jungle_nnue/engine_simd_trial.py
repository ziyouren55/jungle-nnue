"""Frozen precision-preserving SIMD against the original E4a binary."""
import sys,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import subprocess
from .engine_history_trial import HistoryTrial,ROOT,read,write,require
from .engine_direct_den_trial import DenTrial
from .engine.native_direct_den import NativeDenSearcher,audit_den_native,ABI as DEN_SEARCH_ABI,DEN_ABI
from .engine.native_simd import NativeSimdSearcher,audit_simd_native,ABI,SIMD_ABI,SOURCES,build
from .engine.native_history import HISTORY_ABI
from .engine.native_accumulator import ACC_ABI
from .engine.native_search import NativeRules
from .engine.native_terra import NativeEvaluator,digest
from .engine.rules import Position
from .engine.verification import replay
from .restart_matches import _family,make_openings
from .pikafish_transfer.relation_inference import RelationCPU

CONFIG=ROOT/'configs/experiments/engine-search/simd.json'

class Pair:
    def __init__(self,a,b):
        self.arms={'direct_den-native':a,'simd-native':b}; self.off=b; self.identity=b.identity
    def search(self,p,**limits):return self.off.search(p,**limits)

class SimdTrial(DenTrial):
    protocol_path='docs/experiments/engine-search-v1/simd.md'
    off_arm='simd-exact-control'
    label='SIMD Float64'
    ordering_label='simd'
    gate_failure_status='speed_screen_failed'
    def __init__(self,config=CONFIG):
        super().__init__(config)
        self.ARMS=('direct_den-native','simd-native')
        self.worker_module='jungle_nnue.engine_simd_trial'
        self.SOURCES=tuple(dict.fromkeys((*self.SOURCES,*SOURCES,'src/jungle_nnue/engine/native_simd.py','src/jungle_nnue/engine_simd_trial.py')))
    def build_library(self):return build(ROOT,self.BASE/'build')
    def make_rules(self,p):return NativeRules(ROOT/p['library']['path'],expected_abi=ABI)
    def augment_protocol(self,p,lease):
        require(read(self.PARENT/'summary.json')['screen']['score']>=.5,'E4a parent not retained')
        ref=p['models']['M1']
        with_model=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/p['library']['path'],ref['source']['sha256'],ref['artifact']['sha256'])
        try: backend=NativeSimdSearcher(with_model).identity['simd_backend']
        finally:with_model.close()
        require(backend=='avx2','SIMD performance trial requires AVX2')
        p['simd']=dict(abi=SIMD_ABI,backend=backend,precision='Float64',ordered_reduction=True,fma=False)
        p['direct_den']=read(self.PARENT/'protocol.json')['direct_den']
        p['gate']=dict(median_ratio_at_most=.9,p95_ratio_at_most=1.05,exact_non_time_results=True)
        return p
    def prepare(self,lease):
        if (self.BASE/'protocol.json').exists(): return self.check_protocol()
        parent=read(self.PARENT/'protocol.json')
        require(read(self.PARENT/'status.json')['state']=='completed','E2b incomplete')
        require(read(self.CONFIRM/'status.json')['state']=='completed','E2b confirmation incomplete')
        pinned=('engine/native/terra_acc_f64.h',
                'src/jungle_nnue/engine/native_accumulator.py','src/jungle_nnue/engine/rules.py',
                'src/jungle_nnue/engine/game.py','src/jungle_nnue/engine/context.py','src/jungle_nnue/captures.py')
        for ref in parent['code']:
            if ref['path'] in pinned or ref['path'].startswith('src/jungle_nnue/pikafish_transfer/'):
                require(digest((ROOT/ref['path']).read_bytes())==ref['sha256'],'pinned inference or rules differ')
        cases_path=ROOT/'artifacts/runs/engine-search/e0-v1/cases.json'
        require(digest(cases_path.read_bytes())==self.CFG['base_cases_sha256'],'E0 cases changed')
        cases=read(cases_path); source=[self.bound(cases_path),parent['library']]
        source.extend(self.bound(ROOT/f'artifacts/runs/engine-search/e0-v1/game-{i:03}.json') for i in range(8))
        source.extend(self.bound(self.PARENT/p) for p in ('protocol.json','summary.json','rules.json'))
        source.extend(self.bound(self.CONFIRM/p) for p in ('protocol.json','summary.json','blocked.json','openings.json'))
        blocked=set(read(self.CONFIRM/'blocked.json'))
        old_identity=digest((self.CONFIRM/'protocol.json').read_bytes())
        for path in sorted(self.CONFIRM.glob('game-*.json')):
            item=self.load_record(path,old_identity); source.append(self.bound(path))
            blocked.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
        for opening in read(self.CONFIRM/'openings.json')['games']:
            blocked.update(_family(Position.from_dict(s)) for s in replay(opening['log'])[9:])
        blocked.update(_family(Position.from_dict(r['position'])) for r in cases['roots']+cases['tactics'])
        if lease.pulse(stage='exclude_history',prior_games=len(list(self.CONFIRM.glob('game-*.json')))): raise InterruptedError('preparation cancelled')
        openings=make_openings(dict(opening_seed=self.CFG['opening_seed'],opening_count=24,opening_plies=16),blocked)
        write(self.BASE/'blocked.json',sorted(blocked)); write(self.BASE/'openings.json',openings)
        library,receipt=self.build_library(); write(self.BASE/'build/build.json',receipt)
        topology={}
        for cpu in self.CFG['cores']+[self.CFG['host_cpu']]:
            folder=Path('/sys/devices/system/cpu')/f'cpu{cpu}/topology'
            topology[str(cpu)]=[(folder/'physical_package_id').read_text().strip(),(folder/'core_id').read_text().strip()]
        require(len({tuple(v) for v in topology.values()})==len(topology),'CPUs share a physical core')
        source.append(self.bound(ROOT/self.protocol_path))
        protocol=dict(version=self.CFG['version'],experiment_date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),
                      revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                      config=self.bound(self.CONFIG),code=[self.bound(ROOT/p) for p in self.SOURCES],source=source,
                      models=parent['models'],library=self.bound(library),build=receipt,
                      baseline_library=parent['library'],baseline_build=parent['build'],
                      unsafe_columns=parent['unsafe_columns'],openings=self.bound(self.BASE/'openings.json'),
                      blocked=self.bound(self.BASE/'blocked.json'),topology=topology,python=sys.version,
                      primary_profile='depth3',history=dict(key='side/piece/to',bound=16384,bonus_scale=32,bonus_cap=2048,
                      reset='each root; shared across completed and unfinished iterations only within that call'))
        protocol=self.augment_protocol(protocol,lease)
        write(self.BASE/'protocol.json',protocol); return protocol


    def expected_identity(self,p,name,native=True,**unused):
        ref=p['models'][name];mask=bytes(int(j not in p['unsafe_columns'][name]) for j in range(512))
        r=dict(abi='jungle-terra-native-f64-v1',source_sha256=ref['source']['sha256'],artifact_sha256=ref['artifact']['sha256'],accumulator_abi=ACC_ABI,column_mask_sha256=digest(mask),search_abi=ABI if native else DEN_SEARCH_ABI,history_abi=HISTORY_ABI,history_enabled=True,library_sha256=p['library' if native else 'baseline_library']['sha256'],direct_den_abi=DEN_ABI,den_enabled=True)
        if native:r.update(simd_abi=SIMD_ABI,simd_backend=p['simd']['backend'])
        return r
    def load(self,p):
        start=time.perf_counter();models,searchers,portable={},{},{}
        for name,ref in p['models'].items():
            a=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/p['baseline_library']['path'],ref['source']['sha256'],ref['artifact']['sha256'])
            b=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/p['library']['path'],ref['source']['sha256'],ref['artifact']['sha256'])
            pair=Pair(NativeDenSearcher(a),NativeSimdSearcher(b))
            require(pair.identity==self.expected_identity(p,name),'SIMD candidate identity')
            require(pair.arms[self.ARMS[0]].identity==self.expected_identity(p,name,False),'SIMD parent identity')
            models[name]=a;searchers[name]=pair;portable[name]=RelationCPU(read(ROOT/ref['source']['path']))
        return models,searchers,portable,time.perf_counter()-start
    def audit_decision(self,state,d,limits,portable,p,name='M1'):
        native=d['arm']!=self.ARMS[0]
        require(d['arm'] in (*self.ARMS,self.off_arm),'SIMD arm')
        return (audit_simd_native if native else audit_den_native)(state,d,limits,portable,self.expected_identity(p,name,native),512-len(p['unsafe_columns'][name]))
    def compare_depth(self,a,b):
        require(a['value']==b['value'] and [r['value'] for r in a['iterations']]==[r['value'] for r in b['iterations']],'SIMD exact scores')
        return self.compare_fixed(a,b)
    def compare_off(self,a,b):return self.compare_depth(a,b)
    def root_records(self,indices,models,searchers):
        rows=super().root_records(indices,models,searchers)
        for row in rows:
            for rep in range(self.CFG['repeats']):
                pair={d['arm']:d['result'] for d in row['data'] if d['rep']==rep and d['profile']=='nodes960'}
                self.compare_depth(pair[self.ARMS[0]],pair[self.ARMS[1]])
        return rows
    def summarize(self,rows):
        result=HistoryTrial.summarize(self,rows)
        require(all(d['result']['completed_depth']>0 for row in rows for d in row['data']),'SIMD zero completion')
        for row in rows:
            for rep in range(self.CFG['repeats']):
                pair={d['arm']:d['result'] for d in row['data'] if d['rep']==rep and d['profile']=='nodes960'}
                self.compare_depth(pair[self.ARMS[0]],pair[self.ARMS[1]])
        return result

if __name__=='__main__':
    trial=SimdTrial();action=sys.argv[1]
    if action in ('run','verify','worker'):getattr(trial,action)()
    elif action=='status':
        if (trial.BASE/'status.json').exists():print(read(trial.BASE/'status.json'))
    else:raise SystemExit('run | verify | worker | status')
