"""History-off equivalence, exact minimax, root isolation and cancellation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.native_accumulator import NativeAccSearcher, build as build_parent
from jungle_nnue.engine.native_history import NativeHistorySearcher, audit_history_native, build, validate_stats
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import Move, Position, initial_position, legal_moves, play


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory(); cls.folder=Path(cls.temp.name)
        root=Path(__file__).resolve().parents[1]
        parent,_=build_parent(root,cls.folder/'parent'); candidate,_=build(root,cls.folder/'candidate')
        artifact,sha=write_artifact(cls.folder,safe_inputs=True)
        cls.parent_model=NativeEvaluator(artifact,parent,sha)
        cls.model=NativeEvaluator(artifact,candidate,sha)
        cls.parent=NativeAccSearcher(cls.parent_model)
        cls.off=NativeHistorySearcher(cls.model,False); cls.on=NativeHistorySearcher(cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.model.close(); cls.parent_model.close(); cls.temp.cleanup()

    def comparable(self,result):
        r=result.to_dict()
        for key in ('algorithm','native_abi','seconds','history_stats'): r.pop(key,None)
        r['iterations']=[{k:v for k,v in it.items() if k not in ('seconds','cumulative_seconds')} for it in r['iterations']]
        return r

    def test_history_off_preserves_parent_counters_fifo_pv_and_cache(self):
        for p in (initial_position(),Position(initial_position().board,-1),Position(initial_position().board,1,397,197)):
            for cap in (0,1,16,50000):
                limits=dict(max_nodes=256,tt_capacity=cap)
                self.assertEqual(self.comparable(self.off.search(p,**limits)),self.comparable(self.parent.search(p,**limits)))
        with self.assertRaises(ValueError): NativeAccSearcher(self.model)
        with self.assertRaises(ValueError): NativeHistorySearcher(self.parent_model)
        with self.assertRaises(ValueError): NativeHistorySearcher(self.model,1)

    def test_history_preserves_exact_depth_value_and_is_cleared_between_roots(self):
        p=initial_position(); limits=dict(max_depth=3,tt_capacity=16)
        a=self.on.search(p,**limits); b=self.parent.search(p,**limits)
        self.assertEqual(a.value,b.value)
        self.assertAlmostEqual(a.value,search(p,self.parent_model,**limits).value,places=12)
        self.assertGreater(a.history_stats['rewards'],0)
        self.assertGreater(a.history_stats['nonzero_quiets'],0)
        state=p
        for move in a.pv:
            self.assertIn(move,legal_moves(state)); state=play(state,move)
        self.on.search(Position(p.board,-1),max_nodes=128)
        self.assertEqual(self.comparable(a),self.comparable(self.on.search(p,**limits)))
        self.assertEqual(a.history_stats,self.on.search(p,**limits).history_stats)
        for state in (Position(p.board,-1),Position(p.board,1,397,197)):
            self.assertEqual(self.on.search(state,**limits).value,self.parent.search(state,**limits).value)
        self.assertEqual(self.comparable(self.on.search(p,max_nodes=128,use_ordering=False)),
                         self.comparable(self.parent.search(p,max_nodes=128,use_ordering=False)))

    def test_immediate_den_priority_and_interruption_restore_root(self):
        board=[0]*63; board[10]=2; board[62]=-1
        p=Position(tuple(board)); result=self.on.search(p,max_depth=3)
        self.assertEqual(result.move,Move(10,3)); self.assertEqual(result.value,9999)
        p=initial_position()
        for limits in (dict(max_nodes=1),dict(cancel=lambda:True),dict(time_limit=.001),dict(max_nodes=512,tt_capacity=1)):
            result=self.on.search(p,**limits)
            self.assertEqual(result.cache_stats['restored'],1)
            self.assertEqual(result.cache_stats['pushes'],result.cache_stats['pops'])
        self.assertEqual(self.on.search(p,max_nodes=64).nodes,64)

    def test_history_identity_and_counter_corruption_are_rejected(self):
        r=self.on.search(initial_position(),max_nodes=256).to_dict()
        for changes in (dict(max_abs_score=16385),dict(beta_cutoffs=r['beta_cutoffs']+1),dict(enabled=0)):
            with self.assertRaises(ValueError): validate_stats({**r['history_stats'],**changes},r,True)
        bad=deepcopy(r); bad['algorithm']='old'
        with self.assertRaisesRegex(ValueError,'identity'):
            audit_history_native(None,dict(result=bad,native_identity=self.on.identity),{},None,self.on.identity,510)
