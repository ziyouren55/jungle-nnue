"""Frozen E3a history ordering against the original E2b binary and weights."""
from datetime import datetime
import csv
import gc
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from .engine.native_accumulator import NativeAccSearcher, ABI as PARENT_ABI, ACC_ABI, audit_acc_native
from .engine.native_history import ABI, HISTORY_ABI, NativeHistorySearcher, audit_history_native, build
from .engine.native_search import NativeRules
from .engine.native_terra import NativeEvaluator, digest
from .engine.rules import Move, Position, adjudicate, legal_moves, play
from .engine.verification import replay
from .engine.cpu_lanes import verify_intervals
from .engine_root_trial import ROOT, TrialRunner, read, write, require
from .restart_matches import _family, make_openings
from .pikafish_transfer.relation_inference import RelationCPU

CONFIG=ROOT/'configs/experiments/engine-search/e3a.json'


class HistoryPair:
    def __init__(self,parent,candidate,off):
        self.arms={'acc-native':parent,'history-native':candidate}
        self.off=off; self.identity=candidate.identity

    def search(self,position,**limits):
        return self.arms['history-native'].search(position,**limits)


def exact_value(position,evaluator,depth,distance=0):
    """Small independent full-width check for a changed curated tactical answer."""
    end=adjudicate(position)
    if end is not None:
        return (10000-distance)*end.winner*position.side if end.winner else 0.
    if not depth:
        return evaluator(position)
    return max(-exact_value(play(position,m),evaluator,depth-1,distance+1) for m in legal_moves(position))


class HistoryTrial(TrialRunner):
    protocol_path='docs/experiments/engine-search-v1/e3a.md'
    off_arm='history-off'
    off_stat='history_stats'
    label='E3a history'
    ordering_label='history'

    def __init__(self,config=CONFIG):
        super().__init__(config)
        self.ARMS=('acc-native','history-native')
        self.worker_module='jungle_nnue.engine_history_trial'
        self.SOURCES=(*self.SOURCES,'engine/native/terra_acc_f64.cpp','engine/native/terra_acc_f64.h',
                      'engine/native/search_acc_f64.cpp','engine/native/search_history_f64.h',
                      'engine/native/search_history_acc_f64.cpp','src/jungle_nnue/engine/native_accumulator.py',
                      'src/jungle_nnue/engine/native_history.py','src/jungle_nnue/engine_history_trial.py')
        self.PARENT=ROOT/self.CFG['parent']; self.CONFIRM=ROOT/self.CFG['confirmation']

    def build_library(self):
        return build(ROOT,self.BASE/'build')

    def make_rules(self,protocol):
        return NativeRules(ROOT/protocol['library']['path'],expected_abi=ABI)

    def prepare(self,lease):
        if (self.BASE/'protocol.json').exists(): return self.check_protocol()
        parent=read(self.PARENT/'protocol.json')
        require(read(self.PARENT/'status.json')['state']=='completed','E2b incomplete')
        require(read(self.CONFIRM/'status.json')['state']=='completed','E2b confirmation incomplete')
        pinned=('engine/native/terra_f64.cpp','engine/native/terra_acc_f64.cpp','engine/native/terra_acc_f64.h',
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

    def expected_identity(self,protocol,name,native=True,history_enabled=True):
        ref=protocol['models'][name]
        mask=bytes(int(j not in protocol['unsafe_columns'][name]) for j in range(512))
        result=dict(abi='jungle-terra-native-f64-v1',source_sha256=ref['source']['sha256'],
                    artifact_sha256=ref['artifact']['sha256'],accumulator_abi=ACC_ABI,column_mask_sha256=digest(mask),
                    search_abi=ABI if native else PARENT_ABI,
                    library_sha256=protocol['library' if native else 'baseline_library']['sha256'])
        if native: result.update(history_abi=HISTORY_ABI,history_enabled=history_enabled)
        return result

    def load(self,protocol):
        start=time.perf_counter(); models,searchers,portable={},{},{}
        for name,ref in protocol['models'].items():
            parent=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/protocol['baseline_library']['path'],
                                   ref['source']['sha256'],ref['artifact']['sha256'])
            candidate=NativeEvaluator(ROOT/ref['artifact']['path'],ROOT/protocol['library']['path'],
                                      ref['source']['sha256'],ref['artifact']['sha256'])
            pair=HistoryPair(NativeAccSearcher(parent),NativeHistorySearcher(candidate),NativeHistorySearcher(candidate,False))
            require(pair.identity==self.expected_identity(protocol,name),'history candidate identity differs')
            require(pair.arms[self.ARMS[0]].identity==self.expected_identity(protocol,name,False),'E2b parent identity differs')
            require(pair.off.identity==self.expected_identity(protocol,name,history_enabled=False),'history-off identity differs')
            models[name]=parent; searchers[name]=pair; portable[name]=RelationCPU(read(ROOT/ref['source']['path']))
        return models,searchers,portable,time.perf_counter()-start

    def measure(self,p,model,searcher,arm,limits):
        enabled=gc.isenabled(); gc.disable()
        try:
            backend=searcher.off if arm==self.off_arm else searcher.arms[arm]
            start=time.perf_counter(); result=backend.search(p,**limits).to_dict()
            return dict(result=result,elapsed=time.perf_counter()-start,native_identity=backend.identity)
        finally:
            if enabled: gc.enable()
            gc.collect(0)

    def audit_decision(self,state,decision,limits,portable,protocol,name='M1'):
        arm=decision['arm']; safe=512-len(protocol['unsafe_columns'][name])
        if arm==self.ARMS[0]:
            return audit_acc_native(state,decision,limits,portable,self.expected_identity(protocol,name,False),safe)
        require(arm in (self.ARMS[1],self.off_arm),'unknown E3a arm')
        identity=self.expected_identity(protocol,name,history_enabled=arm!=self.off_arm)
        return audit_history_native(state,decision,limits,portable,identity,safe)

    def compare_depth(self,a,b):
        require(a['completed_depth']>0 and a['completed_depth']==b['completed_depth'],'same-depth completion differs')
        require(a['value']==b['value'] and [r['value'] for r in a['iterations']]==[r['value'] for r in b['iterations']],
                'same-depth exact score differs')
        return 0.

    def compare_off(self,parent,off):
        off={k:v for k,v in off.items() if k!=self.off_stat}
        require(TrialRunner.compare_fixed(self,parent,off)==0.,'history-off score is not exact')

    def tactical_summary(self,records,models):
        cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')['tactics']
        hits={name:[] for name in models}; old_hits={name:[] for name in models}; alternates=[]
        for item in records:
            row=cases[item['index']]; a,b=[d['result'] for d in item['data']]
            old=a['move'] in row['answers']; new=b['move'] in row['answers']
            old_hits[item['model']].append((item['index'],old)); hits[item['model']].append((item['index'],new))
            if old and not new:
                p=Position.from_dict(row['position']); child=play(p,Move(*b['move']))
                value=-exact_value(child,models[item['model']],2,1)
                require(value==b['value'],'changed tactical answer is not independently optimal')
                require(item['index']>=18 or value>=9997,'new simple tactical miss')
                alternates.append(dict(model=item['model'],index=item['index'],move=b['move'],value=value))
        scores=lambda mapping:{name:[sum(v for i,v in data if i<18),sum(v for i,v in data if i>=18)] for name,data in mapping.items()}
        return dict(scores=scores(hits),baseline_scores=scores(old_hits),verified_alternates=alternates)

    def tactics(self,protocol,models,searchers,portable):
        cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json'); records=[]; controls=[]
        limits=dict(max_depth=3)
        for name in models:
            for index,row in enumerate(cases['tactics']):
                p=Position.from_dict(row['position']); data=[]
                for arm in self.ARMS:
                    d=dict(arm=arm,**self.measure(p,models[name],searchers[name],arm,limits))
                    self.audit_decision(row['position'],d,limits,portable[name],protocol,name); data.append(d)
                self.compare_depth(*(d['result'] for d in data))
                records.append(dict(model=name,index=index,data=data))
            for index,row in enumerate(cases['roots'][:16]):
                p=Position.from_dict(row['position'])
                a=dict(arm=self.ARMS[0],**self.measure(p,models[name],searchers[name],self.ARMS[0],dict(max_nodes=960)))
                b=dict(arm=self.off_arm,**self.measure(p,models[name],searchers[name],self.off_arm,dict(max_nodes=960)))
                self.compare_off(a['result'],b['result'])
                for d in (a,b): self.audit_decision(row['position'],d,dict(max_nodes=960),portable[name],protocol,name)
                controls.append(dict(model=name,index=index,data=[a,b]))
        return dict(records=records,off_controls=controls,**self.tactical_summary(records,models))

    def root_records(self,indices,models,searchers):
        cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json'); rows=[]
        for index in indices:
            p=Position.from_dict(cases['roots'][index]['position'])
            models['M1'](p); searchers['M1'].search(p,max_nodes=64); data=[]
            for rep in range(self.CFG['repeats']):
                for profile,limits in self.CFG['profiles'].items():
                    group={}
                    for arm in self.ARMS[::(-1 if (index+rep)%2 else 1)]:
                        d=dict(arm=arm,rep=rep,profile=profile,**self.measure(p,models['M1'],searchers['M1'],arm,limits))
                        data.append(d); group[arm]=d['result']
                    if profile=='depth3': self.compare_depth(group[self.ARMS[0]],group[self.ARMS[1]])
            off=dict(arm=self.off_arm,**self.measure(p,models['M1'],searchers['M1'],self.off_arm,dict(max_depth=3)))
            parent=next(d['result'] for d in data if d['arm']==self.ARMS[0] and d['profile']=='depth3' and d['rep']==0)
            self.compare_off(parent,off['result'])
            rows.append(dict(root=index,data=data,off=off,max_score_error=0.))
        return rows

    def summarize(self,rows):
        result=super().summarize(rows); primary=result['depth3']
        result['speed_screen']=primary['paired_median_ratio']<=.9 and primary['p95_ratio']<=1.05
        result['primary_profile']='depth3'
        for profile in self.CFG['profiles']:
            samples=[d['result']['history_stats'] for row in rows for d in row['data'] if d['arm']==self.ARMS[1] and d['profile']==profile]
            result[profile]['history_totals']={key:sum(s[key] for s in samples) for key in samples[0] if key not in ('enabled','max_abs_score')}
            result[profile]['history_max_abs']=max(s['max_abs_score'] for s in samples)
        for arm,source in (('parent',lambda row:row['off']['result']),
                           (self.ordering_label,lambda row:next(d['result'] for d in row['data'] if d['arm']==self.ARMS[1] and d['profile']=='depth3' and d['rep']==0))):
            data=[source(row) for row in rows]; counts=[r['history_stats'] for r in data]; cutoffs=sum(c['beta_cutoffs'] for c in counts)
            primary.setdefault('ordering',{})[arm]=dict(first_cutoff_fraction=sum(c['first_move_cutoffs'] for c in counts)/cutoffs if cutoffs else None,
                mean_cutoff_index=sum(c['cutoff_index_sum'] for c in counts)/cutoffs if cutoffs else None,total_nodes=sum(r['nodes'] for r in data),
                total_evaluations=sum(r['evaluations'] for r in data))
        return result

    def verify(self):
        protocol=self.check_protocol(); identity=digest((self.BASE/'protocol.json').read_bytes())
        checked=self.load_record(self.BASE/'rules.json',identity)
        require(self.rule_check(protocol)==checked['results']['rules'],'recomputed rules differ')
        models,_,portable,_=self.load(protocol); cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')
        tactical=checked['results']['tactics']; records=tactical['records']
        require(len(records)==100 and {(r['model'],r['index']) for r in records}=={(name,i) for name in models for i in range(50)},'tactic coverage differs')
        for item in records:
            require([d['arm'] for d in item['data']]==list(self.ARMS),'tactical arms differ')
            self.compare_depth(*(d['result'] for d in item['data']))
            for d in item['data']: self.audit_decision(cases['tactics'][item['index']]['position'],d,dict(max_depth=3),portable[item['model']],protocol,item['model'])
        computed=self.tactical_summary(records,models)
        require(all(tactical[k]==v for k,v in computed.items()),'tactical scoring differs')
        controls=tactical['off_controls']
        require(len(controls)==32 and {(r['model'],r['index']) for r in controls}=={(name,i) for name in models for i in range(16)},'off control coverage differs')
        for item in controls:
            require([d['arm'] for d in item['data']]==[self.ARMS[0],self.off_arm],'off control arms differ')
            self.compare_off(*(d['result'] for d in item['data']))
            for d in item['data']: self.audit_decision(cases['roots'][item['index']]['position'],d,dict(max_nodes=960),portable[item['model']],protocol,item['model'])
        rows=[]
        for i in range(128):
            row=self.load_record(self.BASE/f'root-{i:03}.json',identity); require(row['root']==i,'root ID differs')
            expected={(rep,profile,arm) for rep in range(self.CFG['repeats']) for profile in self.CFG['profiles'] for arm in self.ARMS}
            require(len(row['data'])==len(expected) and {(d['rep'],d['profile'],d['arm']) for d in row['data']}==expected,'search coverage differs')
            for d in row['data']: self.audit_decision(cases['roots'][i]['position'],d,self.CFG['profiles'][d['profile']],portable['M1'],protocol)
            for rep in range(self.CFG['repeats']):
                data={d['arm']:d['result'] for d in row['data'] if d['rep']==rep and d['profile']=='depth3'}
                self.compare_depth(data[self.ARMS[0]],data[self.ARMS[1]])
            parent=next(d['result'] for d in row['data'] if d['rep']==0 and d['profile']=='depth3' and d['arm']==self.ARMS[0])
            require(row['off']['arm']==self.off_arm and row['max_score_error']==0.,'off marker or depth score differs')
            self.compare_off(parent,row['off']['result'])
            self.audit_decision(cases['roots'][i]['position'],row['off'],dict(max_depth=3),portable['M1'],protocol); rows.append(row)
        workers=[self.load_record(p,identity) for p in self.BASE.glob('worker-*.json')]
        verify_intervals(workers)
        require(sorted(i for w in workers for i in w['roots'])==list(range(128)),'worker coverage differs')
        require(all(w['affinity']==[w['lane']['cpu']] and w['lane']['cpu'] in self.CFG['cores'] for w in workers),'worker affinity differs')
        summary=self.load_record(self.BASE/'summary.json',identity); stats=self.summarize(rows)
        require(summary['stats']==stats and summary['rules']==checked['results']['rules'],'performance summary differs')
        require(self.load_record(self.BASE/'performance.json',identity)['stats']==stats,'performance record differs')
        raw=list(self.BASE.glob('game-*.json'))
        if summary['status']=='completed':
            s=summary['screen']; games=[]; all_games=[]
            families=s['accepted']+s['rejected']
            require(len(s['accepted'])==16 and len(set(families))==len(families) and sorted(families)==list(range(max(families)+1)),'game family prefix differs')
            for f in sorted(families):
                pair=[self.load_record(self.BASE/f'game-{2*f+swap:03}.json',identity) for swap in (0,1)]; overlaps=[]
                for item in pair:
                    overlap=self.validate_game(item,protocol,portable['M1']); require(overlap==item['overlap'],'game overlap differs')
                    require(item['affinity']==[item['lane']['cpu']] and item['lane']['cpu'] in self.CFG['cores'],'game affinity differs')
                    overlaps.append(overlap); all_games.append(item)
                require(any(overlaps)==(f in s['rejected']),'family selection differs')
                if f in s['accepted']: games.extend(pair)
            require(len(raw)==len(all_games),'unaccounted game records'); verify_intervals(all_games)
            require(s==self.summarize_games(games,s['accepted'],s['rejected']),'game statistics differ')
            with (self.BASE/'games.csv').open() as stream: csv_rows=list(csv.DictReader(stream))
            require(len(csv_rows)==32 and {int(r['id']) for r in csv_rows}=={r['id'] for r in games},'game CSV coverage differs')
            require(sum(float(r['score_native']) for r in csv_rows)/32==s['score'],'game CSV score differs')
            require(summary['tactics']==computed['scores'] and summary['max_score_error']==0.,'final acceptance fields differ')
        else:
            require(summary['status']==self.gate_failure_status and not stats['speed_screen'] and not raw,'gate-failed run contains games')
        print('verified '+self.label+':',summary['status'],'128 roots,',len(raw),'raw games',flush=True)


if __name__=='__main__':
    trial=HistoryTrial(); action=sys.argv[1]
    if action=='worker': trial.worker()
    elif action=='run': trial.run()
    elif action=='verify': trial.verify()
    elif action=='pause': trial.BASE.mkdir(parents=True,exist_ok=True); (trial.BASE/'STOP').touch()
    elif action=='status':
        if (trial.BASE/'status.json').exists():
            s=read(trial.BASE/'status.json'); print(s['state'],s['progress'],'used',round(s['used']))
    else: raise SystemExit('run | verify | status | pause | worker')
