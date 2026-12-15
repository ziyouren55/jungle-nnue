"""E2b exact first-layer deltas against the original frozen E2a binary."""
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

from .engine import native_search
from .engine.native_accumulator import (ABI, ACC_ABI, NativeAccumulator, NativeAccSearcher,
                                        audit_acc_native, build)
from .engine.native_terra import NativeEvaluator, digest
from .engine.rules import Position
from .engine.verification import replay
from .engine_root_trial import ROOT, TrialRunner, read, write, require, request
from .restart_matches import _family, make_openings
from .pikafish_transfer.relation_inference import RelationCPU

CONFIG = ROOT / 'configs/experiments/engine-search/e2b.json'


class ArmPair:
    def __init__(self, full, incremental):
        self.arms = {'full-native': full, 'acc-native': incremental}
        self.identity = incremental.identity

    def search(self, position, **limits):
        return self.arms['acc-native'].search(position, **limits)


class AccTrial(TrialRunner):
    def __init__(self, config=CONFIG):
        super().__init__(config)
        self.ARMS = ('full-native', 'acc-native')
        self.worker_module = 'jungle_nnue.engine_acc_trial'
        self.SOURCES = (*self.SOURCES, 'engine/native/terra_acc_f64.cpp', 'engine/native/terra_acc_f64.h',
                        'engine/native/search_acc_f64.cpp', 'src/jungle_nnue/engine/native_accumulator.py',
                        'src/jungle_nnue/engine_acc_trial.py')
        self.PARENT = ROOT / self.CFG['parent']
        self.PROFILE = ROOT / self.CFG['profile']
        self.profile_used = read(self.PROFILE / 'status.json')['used']
        self.CFG['seconds'] -= self.profile_used

    def build_library(self):
        return build(ROOT, self.BASE / 'build')

    def make_rules(self, protocol):
        return native_search.NativeRules(ROOT / protocol['library']['path'], expected_abi=ABI)

    def augment_protocol(self, protocol, lease):
        parent = read(self.PARENT / 'protocol.json')
        require(read(self.PARENT / 'status.json')['state'] == 'completed', 'E2a is incomplete')
        require(read(self.PROFILE / 'status.json')['state'] == 'completed', 'profile is incomplete')
        protocol['baseline_library'] = parent['library']
        protocol['baseline_build'] = parent['build']
        protocol['profile_used_seconds'] = self.profile_used
        protocol['unsafe_columns'] = self.CFG['unsafe_columns']
        refs = [self.PARENT / p for p in ('protocol.json', 'openings.json', 'blocked.json', 'summary.json')]
        refs.extend(self.PROFILE / p for p in ('manifest.json', 'summary.json', 'status.json'))
        protocol['source'].extend(self.bound(p) for p in refs)
        protocol['source'].append(parent['library'])
        blocked = set(read(self.BASE / 'blocked.json')) | set(read(self.PARENT / 'blocked.json'))
        old_identity = digest((self.PARENT / 'protocol.json').read_bytes())
        for path in sorted(self.PARENT.glob('game-*.json')):
            item = self.load_record(path, old_identity); protocol['source'].append(self.bound(path))
            blocked.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
        for opening in read(self.PARENT / 'openings.json')['games']:
            blocked.update(_family(Position.from_dict(s)) for s in replay(opening['log'])[9:])
        openings = make_openings(dict(opening_seed=self.CFG['opening_seed'], opening_count=24, opening_plies=16), blocked)
        write(self.BASE / 'openings.json', openings); write(self.BASE / 'blocked.json', sorted(blocked))
        protocol['openings'] = self.bound(self.BASE / 'openings.json')
        protocol['blocked'] = self.bound(self.BASE / 'blocked.json')
        protocol['source'].append(self.bound(ROOT / 'docs/experiments/engine-search-v1/e2b.md'))
        return protocol

    def expected_identity(self, protocol, name, native=True):
        ref = protocol['models'][name]
        identity = dict(abi='jungle-terra-native-f64-v1', source_sha256=ref['source']['sha256'],
                        artifact_sha256=ref['artifact']['sha256'])
        if not native:
            return dict(identity, search_abi=native_search.ABI, library_sha256=protocol['baseline_library']['sha256'])
        mask = bytes(int(j not in protocol['unsafe_columns'][name]) for j in range(512))
        return dict(identity, search_abi=ABI, library_sha256=protocol['library']['sha256'],
                    accumulator_abi=ACC_ABI, column_mask_sha256=digest(mask))

    def load(self, protocol):
        start = time.perf_counter(); models, searchers, portable = {}, {}, {}
        for name, ref in protocol['models'].items():
            full = NativeEvaluator(ROOT / ref['artifact']['path'], ROOT / protocol['baseline_library']['path'],
                                   ref['source']['sha256'], ref['artifact']['sha256'])
            incremental = NativeEvaluator(ROOT / ref['artifact']['path'], ROOT / protocol['library']['path'],
                                          ref['source']['sha256'], ref['artifact']['sha256'])
            pair = ArmPair(native_search.NativeSearcher(full), NativeAccSearcher(incremental))
            require(pair.identity == self.expected_identity(protocol, name), 'accumulator model identity differs')
            require(pair.arms['full-native'].identity == self.expected_identity(protocol, name, False), 'E2a identity differs')
            models[name] = full; searchers[name] = pair
            portable[name] = RelationCPU(read(ROOT / ref['source']['path']))
        return models, searchers, portable, time.perf_counter()-start

    def measure(self, p, model, searcher, arm, limits):
        enabled = gc.isenabled(); gc.disable()
        try:
            backend = searcher.arms[arm]; start = time.perf_counter()
            result = backend.search(p, **limits).to_dict()
            return dict(result=result, elapsed=time.perf_counter()-start, native_identity=backend.identity)
        finally:
            if enabled: gc.enable()
            gc.collect(0)

    def compare_fixed(self, a, b):
        error = super().compare_fixed({k:v for k,v in a.items() if k!='cache_stats'},
                                      {k:v for k,v in b.items() if k!='cache_stats'})
        require(error == 0, 'exact accumulator score differs')
        return error

    def audit_decision(self, state, decision, limits, portable, protocol, name='M1'):
        if decision['arm'] == self.ARMS[1]:
            return audit_acc_native(state, decision, limits, portable, self.expected_identity(protocol, name),
                                    512-len(protocol['unsafe_columns'][name]))
        require(decision['arm'] == self.ARMS[0], 'unknown E2b arm')
        return native_search.audit_native(state, decision, limits, portable, self.expected_identity(protocol, name, False))

    def rule_check(self, protocol):
        result = super().rule_check(protocol)
        cases = read(ROOT / 'artifacts/runs/engine-search/e0-v1/cases.json')
        logs = [read(ROOT / f'artifacts/runs/engine-search/e0-v1/game-{i:03}.json')['data']['log'] for i in range(8)]
        traces = {}
        for name, ref in protocol['models'].items():
            full = NativeEvaluator(ROOT / ref['artifact']['path'], ROOT / protocol['baseline_library']['path'],
                                   ref['source']['sha256'], ref['artifact']['sha256'])
            incremental = NativeEvaluator(ROOT / ref['artifact']['path'], ROOT / protocol['library']['path'],
                                          ref['source']['sha256'], ref['artifact']['sha256'])
            forward = rollback = 0; mirror = delta = 0
            for log in logs:
                states = [Position.from_dict(s) for s in replay(log)]
                acc = NativeAccumulator(incremental, states[0])
                try:
                    require(acc.trace() == full.trace(states[0]), 'root layer trace differs'); forward += 1
                    for p in states[1:]:
                        acc.push(p); require(acc.trace() == full.trace(p), 'incremental layer trace differs'); forward += 1
                    for p in reversed(states[:-1]):
                        acc.pop(); require(acc.trace() == full.trace(p), 'rollback layer trace differs'); rollback += 1
                    stats = acc.stats(); require(stats['restored'] == 1, 'trace root not restored')
                    mirror += stats['mirror_refreshes']; delta += stats['delta_views']
                finally: acc.close()
            for row in cases['roots'] + cases['tactics']:
                p=Position.from_dict(row['position']); acc=NativeAccumulator(incremental,p)
                try: require(acc.trace()==full.trace(p), 'fixture layer trace differs'); forward+=1
                finally: acc.close()
            full.close(); incremental.close()
            traces[name] = dict(forward=forward, rollback=rollback, mirror_refreshes=mirror, delta_views=delta, max_layer_error=0)
        result['accumulator_traces'] = traces
        return result

    def tactics(self, protocol, models, searchers, portable):
        # Parent decisions come from E2a, rather than the older E1b timing batch.
        cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')
        parent=read(self.PARENT/'rules.json')['results']['tactics']['records']
        records=[]; scores={}
        for name in ('H0','M1'):
            answers=[]
            for i,row in enumerate(cases['tactics']):
                p=Position.from_dict(row['position']); data=[]
                for arm in self.ARMS:
                    decision=dict(arm=arm,**self.measure(p,models[name],searchers[name],arm,dict(max_nodes=960)))
                    self.audit_decision(row['position'],decision,dict(max_nodes=960),portable[name],protocol,name)
                    data.append(decision)
                self.compare_fixed(data[0]['result'],data[1]['result'])
                old=next(item['data'][1]['result'] for item in parent if item['model']==name and item['index']==i)
                self.compare_fixed(old,data[0]['result'])
                answers.append(data[1]['result']['move'] in row['answers'])
                records.append(dict(model=name,index=i,data=data))
            scores[name]=[sum(answers[:18]),sum(answers[18:])]
        return dict(scores=scores,records=records)


if __name__ == '__main__':
    trial = AccTrial(); action=sys.argv[1]
    if action=='worker': trial.worker()
    elif action=='run': trial.run()
    elif action=='verify': trial.verify()
    elif action=='pause': trial.BASE.mkdir(parents=True,exist_ok=True); (trial.BASE/'STOP').touch()
    elif action=='status':
        if (trial.BASE/'status.json').exists():
            s=read(trial.BASE/'status.json'); print(s['state'],s['progress'],'used',round(s['used']+trial.profile_used))
    else: raise SystemExit('run | verify | status | pause | worker')
