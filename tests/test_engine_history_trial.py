"""E3a changes ordering, retains the frozen E2b parent and gates on equal depth."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jungle_nnue.engine_history_trial import HistoryTrial
from jungle_nnue.engine.native_history import ABI, STAT_KEYS
from jungle_nnue.engine.native_accumulator import ABI as PARENT_ABI


class HistoryTrialTests(unittest.TestCase):
    def trial(self):
        return HistoryTrial()

    def test_parent_worker_and_history_switch_are_bound(self):
        trial=self.trial()
        protocol=dict(models={'M1':dict(source=dict(sha256='weights'),artifact=dict(sha256='artifact'))},
                      library=dict(sha256='new'),baseline_library=dict(sha256='old'),unsafe_columns={'M1':[0]})
        parent=trial.expected_identity(protocol,'M1',False); candidate=trial.expected_identity(protocol,'M1')
        off=trial.expected_identity(protocol,'M1',history_enabled=False)
        self.assertEqual((parent['search_abi'],parent['library_sha256']),(PARENT_ABI,'old'))
        self.assertEqual((candidate['search_abi'],candidate['library_sha256'],candidate['history_enabled']),(ABI,'new',True))
        self.assertFalse(off['history_enabled'])
        reply=dict(affinity=[2],identities={'M1':candidate},results=[dict(root=4)])
        with patch('jungle_nnue.engine_root_trial.request',return_value=reply) as request:
            trial.invoke('roots',[4],2,'protocol',protocol)
            self.assertIn('jungle_nnue.engine_history_trial',request.call_args.args[0])
        forged=deepcopy(reply); forged['identities']['M1']=off
        with patch('jungle_nnue.engine_root_trial.request',return_value=forged):
            with self.assertRaises(ValueError): trial.invoke('roots',[4],2,'protocol',protocol)

    def test_equal_depth_allows_different_order_but_off_requires_exact_counts(self):
        trial=self.trial()
        a=dict(completed_depth=1,value=.25,move=[1,2],pv=[[1,2]],nodes=3,evaluations=2,cache_stats={},
               iterations=[dict(value=.25,nodes=3,pv=[[1,2]])])
        b=deepcopy(a); b.update(move=[3,4],pv=[[3,4]],nodes=5)
        self.assertEqual(trial.compare_depth(a,b),0.)
        b['value']+=1e-13
        with self.assertRaises(ValueError):trial.compare_depth(a,b)
        off={**deepcopy(a),'history_stats':{}}; trial.compare_off(a,off)
        off['nodes']+=1
        with self.assertRaises(ValueError):trial.compare_off(a,off)

    def test_speed_gate_uses_depth_not_fixed_nodes(self):
        trial=self.trial(); data=[]
        h={key:0 for key in STAT_KEYS}; h.update(enabled=1,beta_cutoffs=1,first_move_cutoffs=1,cutoff_index_sum=1)
        result=dict(nodes=10,evaluations=5,completed_depth=3,iterations=[dict(nodes=10)],history_stats=h)
        for rep in range(3):
            for profile in trial.CFG['profiles']:
                for arm in trial.ARMS:
                    elapsed=2. if arm==trial.ARMS[0] else (2.2 if profile=='depth3' else 1.)
                    data.append(dict(arm=arm,rep=rep,profile=profile,elapsed=elapsed,result=deepcopy(result)))
        rows=[dict(root=0,data=data,off=dict(result=result))]
        summary=trial.summarize(rows)
        self.assertLess(summary['nodes960']['paired_median_ratio'],.9)
        self.assertFalse(summary['speed_screen'])
        for d in data:
            if d['arm']==trial.ARMS[1] and d['profile']=='depth3':d['elapsed']=1.
            if d['arm']==trial.ARMS[1] and d['profile']=='nodes960':d['elapsed']=2.2
        self.assertTrue(trial.summarize(rows)['speed_screen'])
