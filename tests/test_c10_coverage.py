import unittest,random
from jungle_nnue.c10_data import cycle_groups,nested
from jungle_nnue.c9_targets import mix

class Coverage(unittest.TestCase):
    def test_balanced(self):
        rows=cycle_groups({'a':[1,2,3],'b':[4,5]},random.Random(1729))
        self.assertEqual(sorted(rows),[1,2,3,4,5])
        self.assertEqual(sum(i>3 for i in rows[:2]),1)

    def test_nested(self):
        a=list(range(6144))
        b=list(range(6144,8192))
        big=nested(a,b,8192)
        self.assertEqual(big[:2048],nested(a,b,2048))
        self.assertEqual(len(set(big)),8192)
        self.assertEqual(sum(x>=6144 for x in big[:2048]),512)
        self.assertEqual(mix([1,0,0],[0,1,0],.25),[.75,.25,0])
