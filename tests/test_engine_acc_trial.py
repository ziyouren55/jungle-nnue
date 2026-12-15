"""E2b must retain the E2a binary, budget, worker and exact-score boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.engine_acc_trial import AccTrial
from jungle_nnue.engine_root_trial import DEFAULT
from jungle_nnue.engine.native_accumulator import ABI
from jungle_nnue.engine.native_search import ABI as FULL_ABI


class AccTrialTests(unittest.TestCase):
    def test_profile_budget_and_parent_candidate_library_worker_bindings(self):
        with tempfile.TemporaryDirectory() as folder:
            profile=Path(folder)/'profile'; profile.mkdir()
            (profile/'status.json').write_text(json.dumps(dict(used=20)))
            config=Path(folder)/'config.json'
            config.write_text(json.dumps({**DEFAULT.CFG,'profile':str(profile),'parent':str(Path(folder)/'parent'),
                                          'unsafe_columns':dict(M1=[0])}))
            trial=AccTrial(config)
            self.assertEqual(trial.CFG['seconds'],1780)
            self.assertEqual(DEFAULT.CFG['seconds'],1800)
            protocol=dict(models=dict(M1=dict(source=dict(sha256='weights'),artifact=dict(sha256='artifact'))),
                          library=dict(sha256='new'),baseline_library=dict(sha256='old'),unsafe_columns=dict(M1=[0]))
            full=trial.expected_identity(protocol,'M1',False); candidate=trial.expected_identity(protocol,'M1')
            self.assertEqual((full['search_abi'],full['library_sha256']),(FULL_ABI,'old'))
            self.assertEqual((candidate['search_abi'],candidate['library_sha256']),(ABI,'new'))
            reply=dict(affinity=[2],identities=dict(M1=candidate),results=[dict(root=4)])
            with patch('jungle_nnue.engine_root_trial.request',return_value=reply) as request:
                trial.invoke('roots',[4],2,'protocol',protocol)
                self.assertIn('jungle_nnue.engine_acc_trial',request.call_args.args[0])
            forged=deepcopy(reply); forged['identities']['M1']['library_sha256']='old'
            with patch('jungle_nnue.engine_root_trial.request',return_value=forged):
                with self.assertRaises(ValueError): trial.invoke('roots',[4],2,'protocol',protocol)

    def test_cached_score_must_match_exactly_not_just_within_tolerance(self):
        trial=AccTrial.__new__(AccTrial)
        a=dict(completed_depth=1,value=.25,move=[1,2],pv=[[1,2]],nodes=3,evaluations=2,
               stop_reason='node_budget',iterations=[dict(value=.25,nodes=3,pv=[[1,2]])])
        b=deepcopy(a); b['cache_stats']={}
        self.assertEqual(trial.compare_fixed(a,b),0)
        b['value']+=1e-13
        with self.assertRaisesRegex(ValueError,'exact accumulator score'): trial.compare_fixed(a,b)
