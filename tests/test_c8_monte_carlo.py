"""Terminal label orientation, prefix identity, and the soft-CE equivalence."""
import unittest
import torch

from jungle_nnue.c3_rollouts import label
from jungle_nnue.c3_training import losses
from jungle_nnue.c8_rollouts import trial_identity
from jungle_nnue.c8_training import choose_steps, target
from jungle_nnue.engine.rules import initial_position


class MonteCarloTests(unittest.TestCase):
    def test_terminal_view(self):
        self.assertEqual(label(-1, -1), [1, 0, 0])
        self.assertEqual(label(-1, 1), [0, 1, 0])
        self.assertEqual(label(0, -1), [0, 0, 1])

    def test_soft_ce_is_average_of_same_trajectory_hard_losses(self):
        rows = [{'replicate_id': j, 'wld': item} for j, item in enumerate(
            ([1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]))]
        q = target(rows, 4)
        self.assertEqual(q, [.5, .25, .25])
        raw = torch.tensor([[.4, -.2, .1]], requires_grad=True)
        a, _ = losses(raw, torch.tensor([q]))
        b, _ = losses(raw.expand(4, 3), torch.tensor([row['wld'] for row in rows]))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a, raw)[0], torch.autograd.grad(b, raw)[0])
        with self.assertRaises(ValueError):
            target(rows[1:], 3)

    def test_prefix_couples_seed_but_binds_the_policy(self):
        row = {'id':'g:0','game_id':'g','group_id':'g','split':'train',
               'state':initial_position().to_dict(),'history_ref':{}}
        cfg = {'seed':1729,'policies':{'low':{'nodes':768},'high':{'nodes':3072}}}
        def identity(policy, i):
            return trial_identity(row,policy,i,cfg,{'sha256':'fixed'})
        self.assertEqual(identity('low', 0)['seed'], identity('high', 0)['seed'])
        self.assertNotEqual(identity('low', 0), identity('high', 0))
        self.assertNotEqual(identity('low', 0)['seed'], identity('low', 1)['seed'])
        self.assertEqual(choose_steps(127, 16, 16, 128), 112)
