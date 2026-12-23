"""Exercise J30 opt-in paths without any historical weights."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.experimental_paths import build_probe, open_search, raw_views
from jungle_nnue.engine.native_accumulator import NativeAccumulator
from jungle_nnue.engine.native_terra import digest
from jungle_nnue.engine.rules import initial_position, legal_moves, play
from jungle_nnue.j30.benchmark import signature


class PathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        root = Path(__file__).resolve().parents[1]
        shutil.copytree(root/'engine/native', cls.root/'engine/native')
        patch = Path('engine/experimental/j30-paths.patch')
        (cls.root/patch).parent.mkdir()
        shutil.copy(root/patch, cls.root/patch)
        cls.libs = {m:build_probe(cls.root, cls.root/'artifacts', m) for m in 'AB'}
        artifact, sha = write_artifact(cls.root, safe_inputs=True)
        ref = dict(artifact=dict(path=artifact.name, sha256=digest(artifact.read_bytes())),
                   source=dict(sha256=sha))
        cls.spec = dict(library=cls.libs['A'], models={'x':ref})
        cls.a = open_search(cls.root, cls.spec, 'x')
        cls.b = open_search(cls.root, cls.spec, 'x', path='B', probe=cls.libs['B'])
        for engine in (cls.a,cls.b):
            cls.addClassCleanup(engine.evaluator.close)

    def test_wrong_mode_or_identity_rejected(self):
        for mode,probe in [('other',None),('B',None),('A',self.libs['B']),
                           ('B',dict(self.libs['A'],mode='B')),
                           ('B',dict(self.libs['B'],sha256='0'*64))]:
            with self.assertRaises(ValueError):
                open_search(self.root,self.spec,'x',path=mode,probe=probe)

    def test_no_parent_recursion_and_byte_exact(self):
        p = initial_position()
        stacks = [NativeAccumulator(e.evaluator,p) for e in (self.a,self.b)]
        for s in stacks:
            self.addCleanup(s.close)
        for _ in range(4):
            p = play(p, legal_moves(p)[0])
            for s in stacks:
                s.push(p)
        a,b = stacks
        self.assertEqual(raw_views(a),raw_views(b))
        self.assertEqual(a.trace(),b.trace())
        self.assertEqual((a.stats()['frames_ready'], b.stats()['frames_ready']),(5,1))
        for _ in range(4):
            self.assertEqual(a.pop(),b.pop())
            self.assertEqual(raw_views(a),raw_views(b))
        for s in stacks:
            self.assertEqual(s.stats()['restored'],1)

    def test_interrupt_then_research(self):
        pos = initial_position()
        expected = self.a.search(pos,max_nodes=2048).to_dict()
        stop = self.b.search(pos,cancel=lambda:True).to_dict()
        self.assertEqual(stop['stop_reason'],'cancelled')
        self.assertTrue(stop['cache_stats']['restored'])
        current = self.b.search(pos,max_nodes=2048).to_dict()
        self.assertEqual(signature(current),signature(expected))
        self.assertEqual(current['cache_stats']['delta_views'],0)
        self.assertGreater(expected['cache_stats']['delta_views'],0)
        for key in ('value','tt_hits','root_restored'):
            self.assertNotEqual(signature(dict(current, **{key:None})), signature(expected))

