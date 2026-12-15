"""Focused regression checks for C4 deduplication and fixed label exposure."""
from collections import Counter
import unittest

from jungle_nnue.data.c4_sampling import balanced_plan, candidates, exposure


def make_root(game, ply, label, family, phase='early', tactical=False):
    return {'game': game, 'ply': ply, 'label': label, 'family': family, 'opponent': 'H0',
            'phase': phase, 'side': 1, 'tactical': tactical}


class C4SamplingTests(unittest.TestCase):
    def test_dedup_preserves_tactical_copy_and_distinct_games(self):
        roots = [make_root('a', 20, 'W', 'x'), make_root('a', 22, 'W', 'x', tactical=True),
                 make_root('a', 23, 'W', 'y'), make_root('b', 24, 'W', 'x')]
        self.assertEqual(candidates(roots, 1), [1, 2, 3])
        self.assertEqual(candidates(roots, 4), [1, 3])

    def test_keep_or_reduce_draws_with_aligned_available_support(self):
        roots = [make_root('a', 17, 'W', 'win'), make_root('b', 21, 'L', 'loss'),
                 make_root('c', 27, 'D', 'draw'), make_root('a', 44, 'W', 'win2')]
        legacy = [[0, 0, 1, 2, 2]] * 4
        args = {'seed': 4, 'window_steps': 2}
        matched, _ = balanced_plan(roots, range(len(roots)), legacy, **args)
        changed, audit = balanced_plan(roots, range(len(roots)), legacy, low_draw=0.20, **args)
        self.assertEqual(exposure(roots, matched)['wld'], {'W': 8, 'L': 4, 'D': 8})
        self.assertEqual(exposure(roots, changed)['wld'], {'W': 10, 'L': 6, 'D': 4})
        self.assertTrue(all(x['fallback_cell'] == 0 for x in audit))
        self.assertEqual(changed, balanced_plan(roots, range(len(roots)), legacy, low_draw=0.20, **args)[0])

    def test_empty_class_fails_and_unavailable_stratum_is_counted(self):
        roots = [make_root('a', 20, 'W', 'x'), make_root('b', 88, 'W', 'y', phase='late'),
                 make_root('c', 24, 'D', 'z')]
        with self.assertRaisesRegex(ValueError, 'no eligible D root'):
            balanced_plan(roots, [0], [[0, 2]], seed=17, window_steps=1)
        plan, audit = balanced_plan(roots, [0, 2], [[1, 2]], seed=17, window_steps=1, low_draw=0.20)
        self.assertEqual(plan, [[0, 0]])
        self.assertEqual(Counter({key: audit[0][key] for key in ('fallback_cell', 'same_game_in_batch')}),
                         Counter(fallback_cell=2, same_game_in_batch=1))
