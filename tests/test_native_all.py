"""Remaining ordering/PVS/window options against independent small-tree minimax."""
import ctypes as ct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import test_native_direct_den as ref
from native_fixture import write_artifact
from jungle_nnue.engine.native_tt_hash import build as base_build,NativeTTHashSearcher
from jungle_nnue.engine.native_all import build,NativeAllSearcher
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.native_search import CPosition,CMove
from jungle_nnue.engine.rules import initial_position,legal_moves,play
from jungle_nnue.engine.verification import independent_moves,independent_play,independent_outcome
class AllTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.temp=TemporaryDirectory();f=Path(cls.temp.name);root=Path(__file__).resolve().parents[1];artifact,sha=write_artifact(f,safe_inputs=True)
  lib,_=base_build(root,f/'base');cls.models=[NativeEvaluator(artifact,lib,sha)];cls.base=NativeTTHashSearcher(cls.models[0]);cls.engines={}
  for flags in (1,2,4,8,16,32):
   lib,_=build(root,f/str(flags),flags,ubsan=flags==8);m=NativeEvaluator(artifact,lib,sha);cls.models.append(m);cls.engines[flags]=NativeAllSearcher(m,flags)
 @classmethod
 def tearDownClass(cls):
  for m in cls.models:m.close()
  cls.temp.cleanup()
 def test_fixed_depth_scores_defenses_and_draw_limits(self):
  cases=[initial_position(),ref.position({51:2,52:-1,6:-7}),ref.position({21:6,24:-2,22:-1}),ref.position({2:1,52:-1},ply=399,nc=199),ref.position({0:1,52:-1})]
  for p in cases:
   for depth in (1,2):
    for cap in (0,3,64):
     a=self.base.search(p,max_depth=depth,tt_capacity=cap)
     for e in self.engines.values():
      b=e.search(p,max_depth=depth,tt_capacity=cap);self.assertEqual(b.value,a.value)
      self.assertEqual([(i['depth'],i['value']) for i in b.iterations],[(i['depth'],i['value']) for i in a.iterations])
 def test_independent_minimax_optimal_move(self):
  for p in [ref.position({51:2,52:-1,6:-7}),ref.position({17:2,62:-8}),ref.position({21:6,24:-2,22:-1})]:
   value,best=ref.oracle(p.to_dict(),2,2,self.models[0])
   for e in self.engines.values():
    r=e.search(p,max_depth=2,tt_capacity=3);self.assertEqual(r.value,value);self.assertIn(tuple(r.move.to_list()),best)
 def test_cancel_rollback_and_fresh_root(self):
  p=initial_position()
  for e in self.engines.values():
   self.assertEqual(e.search(p,cancel=lambda:True).stop_reason,'cancelled')
   for q in (p,play(p,legal_moves(p)[0])):self.assertEqual(e.search(q,max_depth=2).value,self.base.search(q,max_depth=2).value)
 def test_see_uses_independent_legal_recaptures(self):
  def swap(p,target,left):
   if not left or independent_outcome(p):return 0
   return max([0]+[100*abs(p['board'][target])-swap(independent_play(p,m),target,left-1) for m in independent_moves(p) if m[1]==target and p['board'][target]])
  e=self.engines[8];fn=e.lib.jungle_engine_explore_see;fn.argtypes=[ct.POINTER(CPosition),ct.POINTER(CMove),ct.POINTER(ct.c_int)];fn.restype=ct.c_int
  for p in [ref.position({51:2,52:-1,6:-7}),ref.position({21:6,24:-2,22:-1}),ref.position({17:2,62:-8}),initial_position()]:
   for m in legal_moves(p):
    expected=100*abs(p.board[m.target])-swap(independent_play(p.to_dict(),m.to_list()),m.target,16);out=ct.c_int()
    self.assertEqual(fn(ct.byref(CPosition.from_position(p)),ct.byref(CMove(m.source,m.target)),ct.byref(out)),0);self.assertEqual(out.value,expected)
