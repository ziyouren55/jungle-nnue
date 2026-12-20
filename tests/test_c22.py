import unittest
from types import SimpleNamespace
from jungle_nnue.c22_policy import select, unsafe
from jungle_nnue.c22_summary import summary
from jungle_nnue.engine.rules import Position, Move, legal_moves, play


class CycleTest(unittest.TestCase):
    def test_fallback(self):
        for side in (1,-1):
            b=[0]*63
            b[28]=1
            b[34]=-1
            p=Position(tuple(b),side)
            a,m=legal_moves(p)[:2]
            g=SimpleNamespace(position=p,moves=[a]*4)
            r=dict(A=a.to_list(),depth=4,normal={'value':0},rows=[
                dict(move=z.to_list(),bound='exact',layers={'4':0,'2':0}) for z in (m,a)])
            self.assertEqual(select(g,r)['moves']['G'],a.to_list())
            r['rows'][0]['layers']={'4':.2,'2':.1}
            self.assertEqual(select(g,r)['moves']['G'],m.to_list())
            r['depth']=2
            self.assertEqual(select(g,r)['moves']['G'],a.to_list())

    def test_den(self):
        b=[0]*63
        b[10]=1
        b[34]=-1
        p=Position(tuple(b))
        self.assertIn([10,3],unsafe(p))
        end=play(p,Move(10,3))
        with self.assertRaises(ValueError):
            play(end,Move(34,33))

    def test_zero(self):
        self.assertIsNone(summary([],10,0)['transitions'][0]['mean'])
        x=dict(A=0,G=0,B=0,U=1,changed=False,reason='left',depth=2)
        self.assertEqual(summary([x],8,1)['transitions'][0]['ci'],[0,0])
