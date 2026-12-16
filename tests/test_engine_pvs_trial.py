"""PVS-off keeps history, parent identity and same-depth engineering gates."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from jungle_nnue.engine_pvs_trial import PvsTrial
from jungle_nnue.engine.native_pvs import ABI,STAT_KEYS
from jungle_nnue.engine.native_history import ABI as PARENT_ABI,STAT_KEYS as HISTORY_KEYS


class PvsTrialTests(unittest.TestCase):
    def test_parent_switch_worker_and_protocol_identity_are_bound(self):
        trial=PvsTrial(); protocol=dict(models={'M1':dict(source=dict(sha256='weights'),artifact=dict(sha256='artifact'))},
                library=dict(sha256='new'),baseline_library=dict(sha256='old'),unsafe_columns={'M1':[0]})
        parent=trial.expected_identity(protocol,'M1',False); candidate=trial.expected_identity(protocol,'M1')
        off=trial.expected_identity(protocol,'M1',pvs_enabled=False)
        self.assertEqual((parent['search_abi'],parent['library_sha256']),(PARENT_ABI,'old'))
        self.assertEqual((candidate['search_abi'],candidate['library_sha256'],candidate['pvs_enabled']),(ABI,'new',True))
        self.assertTrue(parent['history_enabled']); self.assertTrue(off['history_enabled']); self.assertFalse(off['pvs_enabled'])
        reply=dict(affinity=[2],identities={'M1':candidate},results=[dict(root=4)])
        with patch('jungle_nnue.engine_root_trial.request',return_value=reply) as request:
            trial.invoke('roots',[4],2,'protocol',protocol)
            self.assertIn('jungle_nnue.engine_pvs_trial',request.call_args.args[0])
        reply['identities']['M1']=off
        with patch('jungle_nnue.engine_root_trial.request',return_value=reply):
            with self.assertRaises(ValueError):trial.invoke('roots',[4],2,'protocol',protocol)

    def test_pvs_off_must_preserve_history_and_exact_counts(self):
        trial=PvsTrial()
        a=dict(completed_depth=1,value=.25,move=[1,2],pv=[[1,2]],nodes=3,evaluations=2,cache_stats={},
               history_stats={'rewards':1},iterations=[dict(value=.25,nodes=3,pv=[[1,2]])])
        b={**deepcopy(a),'pvs_stats':{}}; trial.compare_off(a,b)
        b['history_stats']['rewards']=2
        with self.assertRaises(ValueError):trial.compare_off(a,b)
        b=deepcopy(a); b['nodes']=5
        self.assertEqual(trial.compare_depth(a,b),0.)
        b['value']+=1e-13
        with self.assertRaises(ValueError):trial.compare_depth(a,b)

    def test_primary_gate_and_exclusive_pvs_node_totals(self):
        trial=PvsTrial(); data=[]
        history={key:0 for key in HISTORY_KEYS}; history.update(enabled=1,beta_cutoffs=1,first_move_cutoffs=1,cutoff_index_sum=1)
        pvs={key:0 for key in STAT_KEYS}; pvs.update(enabled=1,full_window_nodes=4,scout_window_nodes=6,scout_calls=2,fail_lows=2)
        result=dict(nodes=10,evaluations=5,completed_depth=3,iterations=[dict(nodes=10)],history_stats=history,pvs_stats=pvs)
        for rep in range(3):
            for profile in trial.CFG['profiles']:
                for arm in trial.ARMS:
                    elapsed=2. if arm==trial.ARMS[0] else (2.2 if profile=='depth3' else 1.)
                    data.append(dict(arm=arm,rep=rep,profile=profile,elapsed=elapsed,result=deepcopy(result)))
        rows=[dict(root=0,data=data,off=dict(result=result))]; summary=trial.summarize(rows)
        self.assertFalse(summary['speed_screen']); totals=summary['depth3']['pvs_totals']
        self.assertEqual(totals['full_window_nodes']+totals['scout_window_nodes'],30)
        for d in data:
            if d['arm']==trial.ARMS[1] and d['profile']=='depth3':d['elapsed']=1.
        self.assertTrue(trial.summarize(rows)['speed_screen'])
