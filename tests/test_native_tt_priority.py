"""Depth eviction vs independent minimax, collisions and root isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from native_fixture import write_artifact
import test_native_direct_den as reference
from jungle_nnue.engine.native_tt_hash import NativeTTHashSearcher,build
from jungle_nnue.engine.native_tt_priority import NativePrioritySearcher
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.native_search import NativeRules
from jungle_nnue.engine.rules import initial_position,legal_moves,play,Position


class PriorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory();folder=Path(cls.temp.name);root=Path(__file__).resolve().parents[1]
        a,_=build(root,folder/'parent');b,_=build(root,folder/'priority',priority=True,debug=True)
        c,_=build(root,folder/'collisions',priority=True,debug=True,collisions=True,ubsan=True)
        artifact,sha=write_artifact(folder,safe_inputs=True)
        cls.models=[NativeEvaluator(artifact,lib,sha) for lib in (a,b,c)]
        cls.parent=NativeTTHashSearcher(cls.models[0]);cls.new=[NativePrioritySearcher(m) for m in cls.models[1:]]

    @classmethod
    def tearDownClass(cls):
        for model in cls.models:model.close()
        cls.temp.cleanup()

    def test_small_capacity_collisions_match_independent_minimax(self):
        cases=[reference.position({0:1,52:-1}),reference.position({51:2,52:-1,6:-7}),
               reference.position({2:1,52:-1},ply=399,nc=199),reference.position({17:2,62:-8}),
               reference.position({21:6,24:-2,22:-1}),reference.position({15:-7,43:2},-1)]
        for p in cases:
            for depth in (1,2):
                value,best=reference.oracle(p.to_dict(),depth,2,self.models[0])
                for cap in (0,1,3,64):
                    for engine in self.new:
                        r=engine.search(p,max_depth=depth,tt_capacity=cap,stop_on_forced_loss=False)
                        self.assertEqual(r.value,value);self.assertIn(tuple(r.move.to_list()),best)
                        self.assertLessEqual(r.tt_entries,cap)
                        for row in r.iterations:
                            expected,_=reference.oracle(p.to_dict(),row['depth'],2,self.models[0])
                            self.assertEqual(row['value'],expected)

    def test_depth_admission_and_eviction_accounting(self):
        for engine in self.new:
            r=engine.search(initial_position(),max_depth=3,tt_capacity=3)
            stats=engine.policy_stats()
            self.assertGreater(stats['rejected'],0);self.assertGreater(stats['evicted'],0)
            self.assertEqual(stats['admitted']-stats['evicted'],r.tt_entries)
            self.assertEqual(stats['queued'],r.tt_entries)
            self.assertEqual(r.value,self.parent.search(initial_position(),max_depth=3).value)

    def test_cancel_budget_counter_and_root_restore(self):
        root=initial_position();cases=[root,Position(root.board,-1,397,197),play(root,legal_moves(root)[-1])]
        for engine in self.new:
            self.assertEqual(engine.search(root,cancel=lambda:True).stop_reason,'cancelled')
            self.assertEqual(engine.policy_stats()['queued'],0)
            self.assertEqual(engine.search(root,max_nodes=1).completed_depth,0)
            for p in cases:
                a=self.parent.search(p,max_depth=2);b=engine.search(p,max_depth=2,tt_capacity=3)
                self.assertEqual(b.value,a.value)
                self.assertEqual([(i['depth'],i['value']) for i in b.iterations],
                                 [(i['depth'],i['value']) for i in a.iterations])

    def test_identity_and_rule_layout(self):
        with self.assertRaises(ValueError):NativePrioritySearcher(self.models[0])
        for model in self.models[1:]:
            rules=NativeRules(model.lib._name,expected_abi=self.parent.abi)
            self.assertEqual(rules.inspect(initial_position())['position'],initial_position())
