"""Shadow instrumentation must never change search semantics."""
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.native_direct_den import NativeDenSearcher,build as parent_build
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.rules import Position,initial_position

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('profile_engine_lmr',ROOT/'scripts/profile_engine_lmr.py')
profile=importlib.util.module_from_spec(spec); spec.loader.exec_module(profile)

class LmrProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.sched_setaffinity(0,{18})
        cls.temp=TemporaryDirectory(); folder=Path(cls.temp.name)
        old,_=parent_build(ROOT,folder/'old'); new=profile.build(ROOT,folder/'new')
        artifact,sha=write_artifact(folder,safe_inputs=True)
        cls.models=[NativeEvaluator(artifact,p,sha) for p in (old,new)]
        cls.old=NativeDenSearcher(cls.models[0]); cls.new=profile.NativeLmrProfile(cls.models[1])
    @classmethod
    def tearDownClass(cls):
        for m in cls.models:m.close()
        cls.temp.cleanup()
    def compare(self,p,**limits):
        a,b=self.old.search(p,**limits),self.new.search(p,**limits)
        self.assertEqual(profile.comparable(a.to_dict()),profile.comparable(b.to_dict()))
        rows=self.new.profile(b); profile.validate(rows,b.to_dict()); return b,rows
    def test_exact_results_counters_and_interruption(self):
        board=[0]*63
        for sq,pc in {14:2,20:3,42:-2,48:-3}.items():board[sq]=pc
        p=Position(tuple(board),1,0,0)
        total=0
        for cap in (0,7,50000):
            result,rows=self.compare(p,max_depth=5,max_nodes=5000,tt_capacity=cap)
            total+=sum(r['eligible'] for r in rows)
        self.assertGreater(total,0)
        self.compare(initial_position(),max_nodes=64)
        self.compare(p,max_depth=5,max_nodes=1)
    def test_excludes_shallow_and_near_draw(self):
        _,rows=self.compare(initial_position(),max_depth=3,max_nodes=5000)
        self.assertEqual(sum(r['eligible'] for r in rows),0)
        _,rows=self.compare(Position(initial_position().board,1,397,197),max_depth=5,max_nodes=5000)
        self.assertEqual(sum(r['eligible'] for r in rows),0)
        with self.assertRaises(ValueError):NativeDenSearcher(self.models[1])
    def test_rejects_tampered_shadow_counts(self):
        result,rows=self.compare(initial_position(),max_nodes=256)
        for key in ('eligible','outermost_nodes','beta_cutoffs'):
            bad=deepcopy(rows); bad[3][key]+=result.nodes+1
            with self.assertRaises(ValueError):profile.validate(bad,result.to_dict())
        bad=deepcopy(rows); bad[0]['eligible']=1
        with self.assertRaises(ValueError):profile.validate(bad,result.to_dict())
