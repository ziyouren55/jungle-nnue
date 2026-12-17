"""Full-state collisions, make/unmake hashing, FIFO and interrupted-root isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.native_simd import NativeSimdSearcher, build as vector_build
from jungle_nnue.engine.native_tt_hash import NativeTTHashSearcher, build
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.native_search import NativeRules
from jungle_nnue.engine.rules import Position, initial_position, legal_moves, play, Rules


def tree(result):
    data=result.to_dict()
    del data['seconds']
    for row in data['iterations']:
        del row['seconds'], row['cumulative_seconds']
    return data


class TTHashTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory(); folder=Path(cls.temp.name)
        root=Path(__file__).resolve().parents[1]
        a,_=vector_build(root,folder/'old',front=True,block=True)
        b,_=build(root,folder/'hash',debug=True)
        c,_=build(root,folder/'collisions',debug=True,collisions=True,ubsan=True)
        artifact,sha=write_artifact(folder,safe_inputs=True)
        cls.models=[NativeEvaluator(artifact,lib,sha) for lib in (a,b,c)]
        cls.old=NativeSimdSearcher(cls.models[0])
        cls.new=[NativeTTHashSearcher(m) for m in cls.models[1:]]

    @classmethod
    def tearDownClass(cls):
        for model in cls.models:model.close()
        cls.temp.cleanup()

    def compare(self,p,**limits):
        expected=tree(self.old.search(p,**limits))
        for searcher in self.new:self.assertEqual(tree(searcher.search(p,**limits)),expected)

    def test_forced_collisions_keep_full_state_and_fifo(self):
        root=initial_position()
        for p in (root,Position(root.board,-1,397,197),Position(root.board,1,12,0,Rules(16,8))):
            for cap in (0,1,3,64):
                self.compare(p,max_nodes=512,tt_capacity=cap)
        self.compare(Position(root.board,1,2,0,Rules(0,0)),max_depth=3,tt_capacity=3)

    def test_capture_jump_and_den_extensions_restore_hash(self):
        for pieces in ({51:2,52:-1,6:-7},{21:6,24:-2,22:-1},{2:1,52:-1},{17:2,62:-8}):
            board=[0]*63
            for sq,pc in pieces.items():board[sq]=pc
            p=Position(tuple(board),1,399,199)
            self.compare(p,max_depth=2,tt_capacity=3)
            p=Position(tuple(board),1,0,0)
            self.compare(p,max_depth=2,tt_capacity=32)
            for move in legal_moves(p):self.compare(play(p,move),max_depth=1,tt_capacity=3)

    def test_budget_cancel_and_different_roots_do_not_retain_hash(self):
        p=initial_position()
        self.compare(p,max_nodes=1)
        n=self.old.search(p,max_depth=1).nodes
        self.compare(p,max_depth=4,max_nodes=n+1)
        for searcher in self.new:
            self.assertEqual(searcher.search(p,cancel=lambda:True).stop_reason,'cancelled')
            self.assertEqual(tree(searcher.search(p,max_nodes=768)),tree(self.old.search(p,max_nodes=768)))
        self.compare(play(p,legal_moves(p)[-1]),max_nodes=512)

    def test_identity_and_external_rule_layout_are_preserved(self):
        with self.assertRaises(ValueError):NativeTTHashSearcher(self.models[0])
        for model in self.models[1:]:
            rules=NativeRules(model.lib._name, expected_abi=self.old.abi)
            self.assertEqual(rules.inspect(initial_position())['position'],initial_position())
