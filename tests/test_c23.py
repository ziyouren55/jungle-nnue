import unittest
from jungle_nnue.c23 import cases
from jungle_nnue.c23.logic import *
from jungle_nnue.c23.match import schedule
from jungle_nnue.restart_matches import _family
from jungle_nnue.c23.review import packmoves


class FrozenTests(unittest.TestCase):
    def test_rules_labels_and_flags(self):
        cases.test()

    def test_history_and_book(self):
        for seed in (76400000,78400000):
            g=opening(seed)
            self.assertEqual(len(g.moves),16)
            for p in g.positions:
                self.assertEqual(family(p),digest(_family(p)))
            text=packmoves(m.to_list() for m in g.moves)
            self.assertEqual([Move(ord(a)-33,ord(b)-33) for a,b in zip(text[::2],text[1::2])],g.moves)

    def test_block(self):
        rows=[dict(id=str(i),moves=[]) for i in range(16)]
        jobs=next(schedule(rows,['R4-R3','R4-H0','R3-H0'],'main','f'))
        self.assertEqual(len({j['key'] for j in jobs}),192)
        self.assertEqual(Counter(j['side'] for j in jobs),{1:96,-1:96})
        self.assertEqual(jobs,next(schedule(rows[::-1],['R4-R3','R4-H0','R3-H0'],'main','f')))
