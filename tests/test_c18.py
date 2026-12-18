import unittest
import torch
from jungle_nnue.c18_train import score, objective


class ScoreTests(unittest.TestCase):
    def test_scores(self):
        self.assertEqual([score(x) for x in (-9999,-.5,0,.5,9999)], [0,.25,.5,.75,1])
        for x in (float('nan'),2):
            with self.assertRaises(ValueError):
                score(x)

    def test_blend_before_power(self):
        p = torch.tensor([[.6,.4,0.]],requires_grad=True)
        q,z = torch.tensor([.8]),torch.tensor([0.])
        for lam,delta in [(0,.6),(.5,.2),(1,-.2)]:
            loss = objective(p,q,z,lam)
            self.assertAlmostEqual(loss.item(),abs(delta)**2.5)
            g = torch.autograd.grad(loss,p)[0]
            self.assertEqual(g[0,0].sign().item(),1 if delta>0 else -1)

    def test_draw_unidentified(self):
        p = torch.tensor([[.5,.5,0],[0,0,1.]])
        self.assertEqual(objective(p,.5,.5,.5).item(),0)
