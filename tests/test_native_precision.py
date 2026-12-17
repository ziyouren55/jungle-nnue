"""Typed dense layers preserve the reversible F64 feature cache boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from native_fixture import write_artifact
from jungle_nnue.engine_precision_native import build
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.native_tt_hash import NativeTTHashSearcher
from jungle_nnue.engine.native_accumulator import NativeAccumulator
from jungle_nnue.engine.rules import initial_position,legal_moves,play
class PrecisionTests(unittest.TestCase):
    def test_typed_dense_with_reversible_cache(self):
        with TemporaryDirectory() as folder:
            out=Path(folder);artifact,sha=write_artifact(out,safe_inputs=True);root=Path(__file__).resolve().parents[1];pos=initial_position()
            for mode in (32,8,16):
                lib,_=build(root,out/str(mode),mode,ubsan=mode==16);ev=NativeEvaluator(artifact,lib,sha)
                try:
                    accumulator=NativeAccumulator(ev,pos,8)
                    try:
                        first=accumulator.trace();next_pos=play(pos,legal_moves(pos)[0]);accumulator.push(next_pos)
                        self.assertLess(max(abs(a-b) for a,b in zip(accumulator.trace()['probabilities'],ev.probabilities(next_pos))),1e-12)
                        accumulator.pop();self.assertEqual(first,accumulator.trace())
                    finally:accumulator.close()
                    engine=NativeTTHashSearcher(ev);r=engine.search(pos,max_depth=3,max_nodes=10000).to_dict()
                    self.assertTrue(r['root_restored']);self.assertGreater(r['completed_depth'],0)
                    self.assertEqual(engine.search(pos,cancel=lambda:True).stop_reason,'cancelled')
                finally:ev.close()
