"""E2a risks: independent rules, rollback, FIFO tables and interrupted iterations."""
from array import array
import ctypes as ct
import json
from pathlib import Path
import random
import tempfile
from threading import Event, Timer
import unittest

from jungle_nnue.engine.benchmark import paths, audit
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.native_search import NativeRules, NativeSearcher, CPosition, Result, build, ALGORITHM, audit_native, timed
from jungle_nnue.engine.native_terra import NativeEvaluator, ABI, SCHEMA, SPEC, ORDER, digest, shapes
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import Move, Position, Rules, initial_position, legal_moves, play
from jungle_nnue.engine.verification import independent_moves, independent_outcome, independent_play
from jungle_nnue.pikafish_transfer.inference import NUMERICS
from jungle_nnue.pikafish_transfer.relations_v3 import table
from jungle_nnue.pikafish_transfer.terrain_lookup import terrain_lookup


class NativeSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.library, _ = build(Path(__file__).resolve().parents[1], cls.root / 'build')
        cls.rules = NativeRules(cls.library)
        # Small deterministic network encoded directly; export/layout is covered by E1b.
        weights = array('d')
        for name in ORDER:
            shape = shapes()[name]
            count = shape[0] * shape[1] if len(shape) == 2 else shape[0]
            block = array('d', [0.]) * count
            if name == 'fc2.bias':
                block[0], block[1] = .2, -.1
            if name == 'pieces.weight':
                for i in range(3684):
                    block[i * 512] = (i % 7) * .01
                    block[i * 512 + 256] = .02
            if name == 'fc0.weight':
                block[0] = .1
            if name == 'fc2.weight':
                block[0] = .3
            weights.extend(block)
        relations = array('I', [0]) * (17 * 63 * 63 * 17)
        for piece, sources in enumerate(terrain_lookup()):
            for square, entries in enumerate(sources):
                for target, ids, _ in entries:
                    start = ((piece * 63 + square) * 63 + target) * 17
                    relations[start:start+17] = array('I', ids)
        source_sha = 'a' * 64
        meta = dict(schema=SCHEMA, abi=ABI, endian='little', dtype='float64', spec=SPEC, dimensions=3684,
                    numerics=NUMERICS, classes=['win', 'loss', 'draw'], source_sha256=source_sha,
                    vocabulary_sha256=table('terrain').sha256, encoding=dict(table('terrain').contract),
                    weight_order=list(ORDER), weight_shapes=shapes())
        for name, data in (('weights.f64', weights.tobytes()), ('relations.u32', relations.tobytes())):
            (cls.root / name).write_bytes(data)
            meta[name] = dict(sha256=digest(data), size=len(data))
        artifact = cls.root / 'model.json'
        artifact.write_text(json.dumps(meta))
        cls.evaluator = NativeEvaluator(artifact, cls.library, source_sha)
        cls.native = NativeSearcher(cls.evaluator)

    @classmethod
    def tearDownClass(cls):
        cls.evaluator.close()
        cls.temporary.cleanup()

    def assert_state(self, p, sequence=()):
        expected = p.to_dict()
        for m in sequence:
            expected = independent_play(expected, m.to_list())
        out = self.rules.inspect(p, sequence)
        self.assertEqual(out['position'].to_dict(), expected)
        end = independent_outcome(expected)
        self.assertEqual(out['outcome'], end)
        self.assertEqual([m.to_list() for m in out['moves']],
                         [] if end else [list(m) for m in independent_moves(expected)])
        self.assertTrue(out['restored'])

    def test_rule_branches_and_terminal_priority(self):
        cases = [initial_position(), Position(tuple([0] * 63)),
                 Position(initial_position().board, 1, 400, 200),
                 Position(initial_position().board, -1, 400, 200, Rules(0, 0))]
        for side in (1, -1):
            for blocker in (0, 1, -1):
                board = [0] * 63
                board[21], board[24], board[22] = side * 7, -side * 2, blocker
                cases.append(Position(tuple(board), side))
            for a, b, src, dst in ((1, 8, 14, 15), (8, 1, 14, 15),
                                    (1, 1, 21, 22), (1, 1, 22, 21),
                                    (1, 1, 22, 23), (3, 6, 51, 52), (6, 3, 52, 51)):
                board = [0] * 63
                board[src], board[dst] = side * a, -side * b
                cases.append(Position(tuple(board), side))
        for p in cases:
            self.assert_state(p)
            for m in legal_moves(p):
                self.assert_state(p, (m,))
        board = [0] * 63
        board[10], board[48] = 2, -2
        self.assert_state(Position(tuple(board), 1, 399, 199), (Move(10, 3),))
        self.assertEqual(self.rules.inspect(Position(tuple(board), 1, 399, 199), (Move(10, 3),))['outcome'],
                         dict(winner=1, reason='den'))

    def test_random_sequence_rollback_and_independent_path_count(self):
        rng = random.Random(7352026)
        original = initial_position()
        p, sequence = original, []
        for _ in range(40):
            ms = legal_moves(p)
            if not ms:
                break
            m = rng.choice(ms)
            p = play(p, m); sequence.append(m)
            self.assert_state(original, sequence)
        for depth in (0, 1, 2):
            self.assertEqual(self.rules.paths(original, depth), paths(Game(original), depth))
        with self.assertRaisesRegex(ValueError, 'illegal native move'):
            self.rules.inspect(original, (Move(0, 1),))

    def test_search_matches_all_counters_and_iterations_with_fifo_evictions(self):
        p = initial_position()
        positions = [p, Position(p.board, -1), Position(p.board, 1, 397, 197)]
        for p in positions:
            for cap, ordering in ((0, False), (0, True), (1, True), (16, True), (50_000, True)):
                limits = dict(max_nodes=256, tt_capacity=cap, use_ordering=ordering)
                a = search(p, self.evaluator, **limits).to_dict()
                b = self.native.search(p, **limits).to_dict()
                for key in a.keys() - {'algorithm', 'seconds', 'iterations'}:
                    self.assertEqual(a[key], b[key], key)
                self.assertEqual(b['algorithm'], ALGORITHM)
                for left, right in zip(a['iterations'], b['iterations']):
                    for key in left.keys() - {'seconds', 'cumulative_seconds'}:
                        self.assertEqual(left[key], right[key], key)

    def test_terminal_node_boundary_time_cancel_and_restoration(self):
        p = initial_position()
        r = self.native.search(p, max_nodes=1)
        self.assertEqual((r.stop_reason, r.nodes, r.completed_depth, r.value), ('node_budget', 1, 0, None))
        self.assertIn(r.move, legal_moves(p))
        r = self.native.search(p, cancel=lambda: True)
        self.assertEqual((r.stop_reason, r.nodes, r.completed_depth), ('cancelled', 0, 0))
        for terminal in (Position(tuple([0] * 63)), Position(p.board, 1, 400, 200)):
            a, b = search(terminal, self.evaluator), self.native.search(terminal)
            self.assertEqual((a.value, a.nodes, a.move, a.stop_reason), (b.value, b.nodes, b.move, b.stop_reason))
        r = self.native.search(p, time_limit=.01)
        self.assertEqual(r.stop_reason, 'time_budget')
        self.assertGreaterEqual(r.seconds, .01)
        flag = Event()
        timer = Timer(.02, flag.set); timer.start()
        try:
            r = self.native.search(p, cancel=flag.is_set)
        finally:
            timer.join()
        self.assertEqual(r.stop_reason, 'cancelled')
        self.assertLess(r.seconds, 1.)
        # A second root must start with empty tables and the original state.
        self.assertEqual(self.native.search(p, max_nodes=64).nodes, 64)

    def test_bad_abi_headers_limits_and_overflow_rejected(self):
        p = initial_position()
        decision = timed(p, self.native, dict(max_nodes=960))
        with self.assertRaisesRegex(ValueError, 'unknown engine'):
            audit(p.to_dict(), decision, dict(max_nodes=960), None)
        with self.assertRaisesRegex(ValueError, 'identity differs'):
            audit_native(p.to_dict(), decision, dict(max_nodes=960), None, {})
        altered = {**decision, 'result': {**decision['result'], 'algorithm': 'unverified'}}
        with self.assertRaisesRegex(ValueError, 'unknown native search'):
            audit_native(p.to_dict(), altered, dict(max_nodes=960), None, self.native.identity)
        for limits in (dict(max_depth=True), dict(max_nodes=2**63), dict(time_limit=float('nan')),
                       dict(tt_capacity=-1), dict(den_extension_plies=1)):
            with self.assertRaises(ValueError):
                self.native.search(p, **limits)
        bad = CPosition.from_position(p); bad.side = 0
        out, error = Result(), ct.create_string_buffer(256)
        self.assertEqual(self.native.lib.jungle_search_run(self.evaluator.handle, ct.byref(bad), 3, 960, 0.,
                         50_000, 1, 1, None, ct.byref(out), error, len(error)), 1)
        self.assertIn(b'invalid native position header', error.value)
        huge = Position(p.board, 1, 2**63 - 1, 0, Rules(0, 0))
        with self.assertRaisesRegex(ValueError, 'counter overflow'):
            self.native.search(huge)
