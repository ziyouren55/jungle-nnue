"""Selective LMR publishes legal leaf values and never claims full-width proof."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from native_fixture import write_artifact
from jungle_nnue.engine.native_all import build,NativeAllSearcher
from jungle_nnue.engine.rules import initial_position
class SelectiveTests(unittest.TestCase):
 def test_actual_and_shadow_root_integrity(self):
  with TemporaryDirectory() as d:
   from jungle_nnue.engine.native_terra import NativeEvaluator
   f=Path(d);a,sha=write_artifact(f,safe_inputs=True);root=Path(__file__).resolve().parents[1]
   for flags in (64,128,256):
    lib,_=build(root,f/str(flags),flags,ubsan=flags==256)
    model=NativeEvaluator(a,lib,sha)
    try:
     e=NativeAllSearcher(model,flags);r=e.search(initial_position(),max_depth=5,max_nodes=100000,tt_capacity=16).to_dict()
     self.assertTrue(r['root_restored']);self.assertGreater(r['completed_depth'],0)
     self.assertGreaterEqual(e.extra_stats()['lmr_candidates'],0)
     if flags&320:self.assertGreaterEqual(e.lmr_profile()['eligible'],e.lmr_profile()['completed'])
     if flags==256:self.assertNotIn(r['stop_reason'],('proven_win','proven_loss'))
     self.assertEqual(e.search(initial_position(),cancel=lambda:True).stop_reason,'cancelled')
    finally:model.close()
