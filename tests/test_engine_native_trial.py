from copy import deepcopy
import unittest
from unittest.mock import patch

from jungle_nnue import engine_native_trial as trial
from jungle_nnue.engine.native_terra import ABI


class NativeTrialTests(unittest.TestCase):
    def result(self):
        return dict(completed_depth=1,value=.2,move=[0,1],pv=[[0,1]],nodes=3,evaluations=2,stop_reason='node_budget')

    def test_zero_iteration_and_changed_pv_do_not_pass_equivalence(self):
        a=self.result();b=deepcopy(a);b['completed_depth']=0;b['value']=None
        with self.assertRaisesRegex(ValueError,'zero'):trial.equal_fixed(a,b)
        b=self.result();b['pv']=[[0,2]]
        with self.assertRaisesRegex(ValueError,'PV'):trial.equal_fixed(a,b)
        b=self.result();b['value']=.20001
        with self.assertRaisesRegex(ValueError,'score'):trial.equal_fixed(a,b)

    def test_worker_cannot_replace_native_identity_or_omit_roots(self):
        manifest=dict(models={'M1':dict(source={'sha256':'source'},sha256='artifact')},
                      build={'library_sha256':'library'})
        identity=dict(abi=ABI,source_sha256='source',artifact_sha256='artifact',library_sha256='library')
        reply=dict(results=[],native_identity={'M1':dict(identity,abi='unknown')})
        with patch.object(trial,'request',return_value=reply),patch.object(trial,'read',return_value=manifest), \
                patch.object(trial,'cfg',return_value={'worker_timeout':1,'out':'artifacts/runs/test'}):
            with self.assertRaisesRegex(ValueError,'identity'):trial.invoke('roots',[0],0,'run')
            reply['native_identity']['M1']=identity
            with self.assertRaisesRegex(ValueError,'missing'):trial.invoke('roots',[0],0,'run')
