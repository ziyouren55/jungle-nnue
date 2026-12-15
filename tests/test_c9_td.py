import unittest
from unittest.mock import patch
from jungle_nnue.c9_targets import align,mix,returns,average

class Targets(unittest.TestCase):
    def test_side(self):
        p=[.2,.7,.1]
        self.assertEqual(align(p,1,-1),[.7,.2,.1])
        self.assertEqual(align(p,-1,-1),p)
        with self.assertRaises(AssertionError):align([.9,.2,0],1,1)

    def test_prefix(self):
        self.assertEqual(average([[1,0,0],[0,1,0],[1,0,0],[0,0,1]]),[.5,.25,.25])
        a,b=[1,0,0],[0,1,0]
        self.assertEqual(mix(a,b,0),a)
        self.assertEqual(mix(a,b,1),b)
        self.assertEqual(mix(a,b,.25),[.75,.25,0])

    @patch('jungle_nnue.c9_targets.independent_outcome')
    def test_boundary(self,outcome):
        states=[dict(side=(-1)**i,ply=i) for i in range(4)]
        from jungle_nnue.c9_targets import digest
        predictions={digest(s):[.2,.7,.1] for s in states}
        self.assertEqual(returns(states,0,1,1,predictions)[0],[.7,.2,.1])
        self.assertEqual(returns(states,0,1,2,predictions)[0],[.2,.7,.1])
        for winner,z in [(1,[1,0,0]),(-1,[0,1,0]),(0,[0,0,1])]:
            outcome.return_value={'winner':winner}
            for n in (3,4):self.assertEqual(returns(states,0,winner,n,{}),(z,None))
        outcome.return_value=None
        with self.assertRaises(ValueError):returns(states,0,0,3,{})
