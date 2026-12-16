"""Bind frozen E3a, independent switches, depth gate and exact disabled control."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from jungle_nnue.engine_root_trial import TrialRunner

from jungle_nnue.engine_exchange_trial import ExchangeTrial
from jungle_nnue.engine.native_exchange import ABI,KEYS
from jungle_nnue.engine.native_direct_den import ABI as PARENT_ABI,KEYS as DEN_KEYS
from jungle_nnue.engine.native_history import STAT_KEYS as HISTORY_KEYS


class ExchangeTrialTests(unittest.TestCase):
    def test_parent_identity_and_worker_keep_history(self):
        trial=ExchangeTrial()
        protocol=dict(models={'M1':dict(source=dict(sha256='weights'),artifact=dict(sha256='artifact'))},
                      library=dict(sha256='new'),baseline_library=dict(sha256='old'),unsafe_columns={'M1':[0]})
        parent=trial.expected_identity(protocol,'M1',False); candidate=trial.expected_identity(protocol,'M1')
        off=trial.expected_identity(protocol,'M1',exchange_enabled=False)
        self.assertEqual((parent['search_abi'],parent['library_sha256']),(PARENT_ABI,'old'))
        self.assertEqual((candidate['search_abi'],candidate['library_sha256']),(ABI,'new'))
        self.assertTrue(candidate['history_enabled']); self.assertTrue(off['history_enabled']); self.assertFalse(off['exchange_enabled'])
        reply=dict(affinity=[2],identities={'M1':candidate},results=[dict(root=4)])
        with patch('jungle_nnue.engine_root_trial.request',return_value=reply) as request:
            trial.invoke('roots',[4],2,'protocol',protocol)
            self.assertIn('jungle_nnue.engine_exchange_trial',request.call_args.args[0])
        forged=deepcopy(reply); forged['identities']['M1']=off
        with patch('jungle_nnue.engine_root_trial.request',return_value=forged):
            with self.assertRaises(ValueError):trial.invoke('roots',[4],2,'protocol',protocol)

    def test_off_requires_exact_counts_while_enabled_values_may_change(self):
        trial=ExchangeTrial()
        a=dict(completed_depth=1,value=.25,move=[1,2],pv=[[1,2]],nodes=3,evaluations=2,cache_stats={},
               history_stats={},iterations=[dict(value=.25,nodes=3,pv=[[1,2]])])
        b=deepcopy(a); b.update(move=[3,4],pv=[[3,4]],nodes=5)
        b['value']+=.5
        self.assertEqual(trial.compare_depth(a,b),0.)
        self.assertEqual(TrialRunner.gate_failure_status,'speed_screen_failed')
        self.assertEqual(trial.gate_failure_status,'preflight_screen_failed')
        off={**deepcopy(a),'exchange_stats':{}}; trial.compare_off(a,off)
        off['history_stats']={'rewards':1}
        with self.assertRaises(ValueError):trial.compare_off(a,off)

    def test_quality_gate_accepts_bounded_cost_and_rejects_regression(self):
        trial=ExchangeTrial(); data=[]
        history={key:0 for key in HISTORY_KEYS}; history.update(enabled=1,beta_cutoffs=1,first_move_cutoffs=1,cutoff_index_sum=1)
        stats={key:0 for key in DEN_KEYS}; ex={key:0 for key in KEYS}
        result=dict(nodes=10,evaluations=5,completed_depth=3,iterations=[dict(nodes=10)],history_stats=history,den_stats=dict(totals=stats),exchange_stats=dict(totals=ex))
        for rep in range(3):
            for profile in trial.CFG['profiles']:
                for arm in trial.ARMS:
                    data.append(dict(arm=arm,rep=rep,profile=profile,elapsed=1. if arm==trial.ARMS[0] else 1.4,result=deepcopy(result)))
        rows=[dict(root=0,data=data,off=dict(result=result))]
        tactics=dict(new_errors=[],one_ply_scores={name:dict(parent=40,candidate=42,improved=2,regressed=0) for name in ('H0','M1')})
        with patch('jungle_nnue.engine_exchange_trial.read',return_value=dict(results=dict(tactics=tactics))):
            self.assertTrue(trial.summarize(rows)['speed_screen'])
            tactics['one_ply_scores']['H0']['regressed']=1
            self.assertFalse(trial.summarize(rows)['speed_screen'])
            tactics['one_ply_scores']['H0']['regressed']=0
            for d in data:
                if d['arm']==trial.ARMS[1] and d['profile']=='depth3':d['elapsed']=1.6
            self.assertFalse(trial.summarize(rows)['speed_screen'])
