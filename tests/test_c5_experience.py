"""C5 guards for nested density comparisons and per-root exposure control."""
from collections import Counter
import unittest

from jungle_nnue.data.c5_experience import batch_stream, representative_order, select_games, split_components


def game(index, roots=45):
    return {'id': f'g{index}', 'opponent': 'H0' if index % 2 else 'H128', 'h0_color': 1 if index % 3 else -1,
            'ending': {'winner': int(index % 5 != 0)}, 'board_families': roots}


class C5ExperienceTests(unittest.TestCase):
    def test_selects_nested_equal_root_arms_and_scale_control(self):
        sets = select_games([game(i) for i in range(1100)], seed=1729)
        self.assertEqual({name: len(ids) for name, ids in sets.items()},
                         {'D40': 256, 'D20': 512, 'D10': 1024, 'D20-small': 256})
        self.assertTrue(set(sets['D40']) < set(sets['D20']) < set(sets['D10']))
        self.assertTrue(set(sets['D20-small']) < set(sets['D20']))

    def test_drops_d40_when_unavailable_without_shrinking_other_arms(self):
        sets = select_games([game(i, 30) for i in range(800)], seed=1729)
        self.assertEqual({name: len(ids) for name, ids in sets.items()},
                         {'D20': 384, 'D10': 768, 'D20-small': 192})

    def test_cross_game_components_stay_together(self):
        games = [game(i) for i in range(100)]
        cohorts = {f'g{i}': [f'g{i}', f'g{i+1}'] for i in range(0, 100, 2)}
        split = split_components(games, cohorts, 0.15, seed=1729)
        self.assertEqual({v[1] for v in split.values()}, {'train', 'dev'})
        self.assertTrue(all(split[f'g{i}'] == split[f'g{i+1}'] for i in range(0, 100, 2)))

    def test_keeps_exact_rules_state_and_exposure_caps(self):
        rows = [{'board_family': str(i//2), 'game_id': str(i//8), 'position': {'ply': i},
                 'target_wld': [[1,0,0],[0,1,0],[0,0,1]][i%3]} for i in range(90)]
        chosen = representative_order(rows, 32, '1729:g0')
        self.assertEqual(len({r['board_family'] for r in chosen}), 32)
        self.assertTrue(all(row in rows for row in chosen))
        plans, audit = batch_stream(rows, {'W': 38,'L':32,'D':30}, 15, 16, 1729)
        visits = Counter(i for batch in plans for i in batch)
        self.assertEqual(len(plans), 15)
        self.assertEqual(sum(visits.values()), 240)
        self.assertLessEqual(max(visits.values()), audit['cap'])
        self.assertGreaterEqual(len(visits), 81)
