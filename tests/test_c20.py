"""C20 diagnostics: boundary semantics and forced-terminal checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jungle_nnue import c20_proof as proof
from jungle_nnue.c20_history import segments, Position, remaining, legal_moves, go, adjudicate


class LoopTest(unittest.TestCase):
    def test_threshold_excludes_opening_and_ignores_clock(self):
        board=[0]*63
        board[6]=-6
        board[62]=6
        states=[Position(tuple(board),(-1)**i,i,i) for i in range(40)]
        self.assertEqual(list(segments(states[:-1])),[])
        self.assertEqual(list(segments(states)),[(16,39)])
        self.assertEqual(remaining(states[-1]),161)


class ProofTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory()
        with patch.object(proof,'OUT',Path(cls.tmp.name)):
            proof.initialize()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_immediate_den_before_draw_and_cutoff(self):
        b=[0]*63
        b[2]=6
        b[40]=-1
        p=Position(tuple(b),1,399,199)
        self.assertEqual(proof.bound(p,1,1,1)['value'],1)
        self.assertEqual(proof.bound(p,1,1,1,0)['value'],-1)
        self.assertEqual(proof.bound(p,0,1,2)['value'],0)
        self.assertEqual(proof.bound(p,1,-1,2)['value'],0)

    def test_against_python_minimax(self):
        def oracle(p,d,s,goal):
            end=adjudicate(p)
            if end:
                return (end.winner==s and (goal!=1 or end.reason=='den')) or (goal==2 and end.winner==0)
            if d==0:
                return False
            return (any if p.side==s else all)(oracle(go(p,m),d-1,s,goal) for m in legal_moves(p))
        for count in [15,198]:
            b=[0]*63
            b[9],b[2],b[12]=-1,2,-5
            p=Position(tuple(b),-1,201,count)
            for s in (-1,1):
                for goal in range(3):
                    self.assertEqual(proof.bound(p,4,s,goal)['value'],oracle(p,4,s,goal))
