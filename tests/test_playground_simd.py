"""Opt-in SIMD asset/transport faults leave playground state untouched."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from jungle_nnue import playground_simd as simd
from jungle_nnue.engine.native_transport import request as native_request
from jungle_nnue.engine.rules import initial_position, legal_moves
from jungle_nnue.playground import Conflict, Playground
from jungle_nnue.playground_agent import compact_state
from jungle_nnue.playground_opponents import MIXED_TERRA_H512

class Dummy:
    def probabilities(self, position):return .6,.1,.3
    def __call__(self, position):return .5

class PlaygroundSimdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]
        if not (cls.root/simd.PROTOCOL_PATH).exists():
            raise unittest.SkipTest('E6 frozen SIMD assets are not installed')
        cls.identity=simd.validate_backend(cls.root)
        cls.protocol=simd.frozen_binding(cls.root)

    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.service=Playground(self.root,loader=lambda name:Dummy(),archive=Path(self.temp.name))

    def new(self, **extra):
        return self.service.new(dict(model=MIXED_TERRA_H512,human_side=-1,search_mode='time',
                                     think_time_ms=100,search_backend=simd.BACKEND,**extra))

    def test_opt_in_is_strict_and_asset_hash_or_abi_failure_creates_no_session(self):
        for values in (dict(model='P-H128-R10-seed1729',search_mode='time',think_time_ms=100),
                       dict(model=MIXED_TERRA_H512,search_mode='depth',depth=2),
                       dict(model=MIXED_TERRA_H512,search_mode='time',think_time_ms=True)):
            with self.assertRaises(ValueError):self.service.new({**values,'search_backend':simd.BACKEND})
        self.assertEqual(self.service.sessions,{})
        with patch.object(simd,'PROTOCOL_SHA256','wrong'):
            with self.assertRaisesRegex(ValueError,'协议'):self.new()
        for name in ('library','artifact'):
            broken=deepcopy(self.protocol)
            ref=broken['library'] if name=='library' else broken['models']['H0']['artifact']
            ref['sha256']='wrong'
            with patch.object(simd,'read',return_value=broken):
                with self.assertRaisesRegex(ValueError,'改变'):self.new()
        with patch.object(simd,'NativeSimdSearcher',side_effect=ValueError('bad ABI')):
            with self.assertRaisesRegex(ValueError,'ABI'):self.new()
        self.assertEqual(self.service.sessions,{})

    def test_real_crash_truncated_response_hang_and_cancel_are_bounded(self):
        state=self.new();payload=dict(id=state['id'],revision=0)
        commands=[('crash','import sys;sys.exit(7)',RuntimeError),
                  ('truncated',"print('{')",ValueError),
                  ('hang','import time;time.sleep(20)',TimeoutError)]
        for name,code,error in commands:
            def faulty(command,message,identity,timeout,cancel=None):
                return native_request([sys.executable,'-c',code],message,identity,.08,cancel)
            started=time.perf_counter()
            with patch.object(simd,'request',side_effect=faulty):
                with self.assertRaises(ValueError):self.service.ai(payload)
            self.assertLess(time.perf_counter()-started,.8,name)
            self.assertEqual(self.service.state_by_id(state['id']),state)
        with self.assertRaises(InterruptedError):
            simd.choose(self.root,initial_position(),100,self.identity,cancel=lambda:True)
        self.assertEqual(self.service.state_by_id(state['id']),state)

    def test_zero_completion_and_forged_identity_cannot_advance(self):
        state=self.new();payload=dict(id=state['id'],revision=0)
        zero=dict(result=dict(completed_depth=0,move=None),elapsed=.01,native_identity=self.identity)
        with patch.object(simd,'request',return_value=zero):
            with self.assertRaisesRegex(ValueError,'未完成一层'):self.service.ai(payload)
        self.assertEqual(self.service.state_by_id(state['id']),state)
        bad_identity={**self.identity,'simd_backend':'unknown'}
        with self.assertRaises(ValueError):simd.choose(self.root,initial_position(),100,bad_identity)
        self.assertEqual(self.service.state_by_id(state['id']),state)

    def test_worker_watchdog_and_complete_decision_audit_reject_tampering(self):
        state=self.new();identity=state['native_identity']
        result,decision,seconds=simd.choose(self.root,initial_position(),100,identity)
        self.assertGreater(result['completed_depth'],0)
        self.assertIn(result['move'],[m.to_list() for m in legal_moves(initial_position())])
        self.assertGreaterEqual(seconds,decision['elapsed'])
        for mutator in ('move','identity','score'):
            bad=deepcopy(decision)
            if mutator=='move':bad['result']['move']=[0,62]
            elif mutator=='identity':bad['native_identity']['library_sha256']='wrong'
            else:bad['result']['iterations'][0]['value']+=.1
            with patch.object(simd,'request',return_value=bad):
                with self.assertRaises(ValueError):self.service.ai(dict(id=state['id'],revision=0))
            self.assertEqual(self.service.state_by_id(state['id']),state)
        with patch.object(simd,'request',side_effect=TimeoutError) as mock:
            with self.assertRaises(TimeoutError):simd.choose(self.root,initial_position(),500,identity)
            self.assertEqual(mock.call_args.args[3],2.5)

    def test_all_ui_budgets_real_native_search_and_undo_export(self):
        initial=None
        for budget in (100,500,1000,3000):
            state=self.service.new(dict(model=MIXED_TERRA_H512,human_side=1,search_mode='time',
                                       think_time_ms=budget,search_backend=simd.BACKEND))
            if initial is None:initial=state
            moved=self.service.move(dict(id=state['id'],revision=0,move=state['legal_moves'][0]))
            reply=self.service.ai(dict(id=state['id'],revision=1))
            self.assertEqual(reply['position']['ply'],2)
            self.assertEqual(reply['search_backend'],simd.BACKEND)
            self.assertEqual(reply['last_search']['native_identity'],self.identity)
            self.assertEqual(reply['last_search']['limits']['time_limit'],budget/1000)
            self.assertGreater(reply['last_search']['completed_depth'],0)
            compact=compact_state(reply)
            self.assertEqual(compact['native_identity'],self.identity)
            self.assertEqual(compact['search']['search_backend'],simd.BACKEND)
            exported=self.service.export(state['id'])
            self.assertEqual(exported['decisions'][-1]['native_identity'],self.identity)
            self.assertFalse(exported['formal_experiment'])
            with self.assertRaises(Conflict):self.service.ai(dict(id=state['id'],revision=1))
            restored=self.service.undo(dict(id=state['id'],revision=2))
            self.assertEqual(restored['position'],state['position'])
            self.assertEqual(restored['native_identity'],self.identity)

if __name__=='__main__':unittest.main()
