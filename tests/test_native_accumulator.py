"""Exact deltas, lazy frames, fixed views, mirror/river changes and interruption."""
import ctypes as ct
from pathlib import Path
import random
import tempfile
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.native_accumulator import NativeAccumulator, NativeAccSearcher, build, column_mask, validate_stats
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import Move, Position, Rules, initial_position, legal_moves, play


class NativeAccumulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(); cls.folder = Path(cls.temp.name)
        cls.library, _ = build(Path(__file__).resolve().parents[1], cls.folder/'build')
        artifact, sha = write_artifact(cls.folder, safe_inputs=True)
        cls.evaluator = NativeEvaluator(artifact, cls.library, sha)
        cls.searcher = NativeAccSearcher(cls.evaluator)

    @classmethod
    def tearDownClass(cls):
        cls.evaluator.close(); cls.temp.cleanup()

    def test_exact_and_fallback_columns_on_long_sequence_and_branch_rollback(self):
        mask = column_mask(self.evaluator)
        self.assertEqual([i for i, v in enumerate(mask) if not v], [0, 256])
        p = initial_position(); acc = NativeAccumulator(self.evaluator, p)
        self.assertEqual(acc.stats()['frames_ready'], 0)
        rng = random.Random(73741); states = [p]
        try:
            self.assertEqual(acc.trace(), self.evaluator.trace(p))
            for _ in range(80):
                ms = legal_moves(p)
                if not ms: break
                p = play(p, rng.choice(ms)); states.append(p); acc.push(p)
                self.assertEqual(acc.trace(), self.evaluator.trace(p))
            self.assertGreater(acc.stats()['delta_rows'], 0)
            self.assertGreater(acc.stats()['unsafe_rows'], 0)
            for expected in reversed(states[:-1]):
                self.assertEqual(acc.pop(), expected)
                self.assertEqual(acc.trace(), self.evaluator.trace(expected))
            self.assertEqual(acc.stats()['restored'], 1)
            child = play(states[0], legal_moves(states[0])[-1]); acc.push(child)
            self.assertEqual(acc.trace(), self.evaluator.trace(child)); acc.pop()
            self.assertEqual(acc.trace(), self.evaluator.trace(states[0]))
        finally: acc.close()
        fresh=NativeEvaluator(self.folder/'model.json',self.library,'a'*64)
        closed=NativeAccumulator(fresh,p); fresh.close()
        try:
            with self.assertRaisesRegex(ValueError,'closed'): closed.trace()
        finally: closed.close()

    def test_unmoved_lion_relation_mirror_switch_and_context(self):
        board = list(initial_position().board)
        for pc, dst in ((7, 21), (-2, 24), (1, 22)):
            board[board.index(pc)] = 0; board[dst] = pc
        p = Position(tuple(board)); acc = NativeAccumulator(self.evaluator, p)
        try:
            old = acc.trace(); child = play(p, Move(22, 29)); acc.push(child)
            new = acc.trace(); self.assertEqual(new, self.evaluator.trace(child))
            self.assertNotEqual(old['views'], new['views'])
            self.assertGreater(acc.stats()['delta_rows'], 0)
            acc.pop(); self.assertEqual(acc.trace(), old)
        finally: acc.close()
        board = [0]*63; board[14], board[20], board[0] = 1, 2, -3
        p = Position(tuple(board)); acc = NativeAccumulator(self.evaluator, p)
        try:
            acc.trace()
            for move in (Move(14,15), Move(0,7), Move(15,16), Move(7,0), Move(16,17)):
                p = play(p,move); acc.push(p)
                self.assertEqual(acc.trace(), self.evaluator.trace(p))
            self.assertGreater(acc.stats()['mirror_refreshes'], 0)
        finally: acc.close()

    def test_search_counters_pv_and_fifo_match_independent_python(self):
        for p in (initial_position(), Position(initial_position().board,-1),
                  Position(initial_position().board,1,397,197)):
            for cap, ordering in ((0,False),(0,True),(1,True),(16,True),(50000,True)):
                limits = dict(max_nodes=256, tt_capacity=cap, use_ordering=ordering)
                a=search(p,self.evaluator,**limits).to_dict(); b=self.searcher.search(p,**limits).to_dict()
                for key in a.keys()-{'algorithm','seconds','iterations'}:
                    self.assertEqual(a[key],b[key],key)
                for left,right in zip(a['iterations'],b['iterations']):
                    for key in left.keys()-{'seconds','cumulative_seconds'}:
                        self.assertEqual(left[key],right[key],key)
                validate_stats(b['cache_stats'],510)

    def test_zero_cancel_time_capacity_and_bad_turn_do_not_corrupt_root(self):
        p=initial_position()
        for limits in (dict(max_nodes=1),dict(cancel=lambda:True),dict(time_limit=.01)):
            result=self.searcher.search(p,**limits)
            self.assertEqual(result.cache_stats['restored'],1)
            self.assertEqual(result.cache_stats['pushes'],result.cache_stats['pops'])
        self.assertEqual(self.searcher.search(p,max_nodes=64).nodes,64)
        acc=NativeAccumulator(self.evaluator,p,capacity=1)
        try:
            with self.assertRaisesRegex(ValueError,'capacity'): acc.push(play(p,legal_moves(p)[0]))
            with self.assertRaisesRegex(ValueError,'root'): acc.pop()
            self.assertEqual(acc.trace(),self.evaluator.trace(p))
        finally: acc.close()
        acc=NativeAccumulator(self.evaluator,p)
        try:
            with self.assertRaisesRegex(ValueError,'turn or rules'): acc.push(p)
            self.assertEqual(acc.stats()['pushes'],0)
            self.assertEqual(acc.trace(),self.evaluator.trace(p))
        finally: acc.close()
