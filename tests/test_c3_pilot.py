"""Terminal labels, exact search targets, and the same-data C1/C3 comparison."""
import copy
from collections import Counter
import unittest

import torch

from jungle_nnue.c3_expansion import evaluation_inventory, rollout_inventory, summarize_games
from jungle_nnue.c3_rollouts import audit_record, label, search_target
from jungle_nnue.c3_training import batches, losses
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import initial_position
from test_engine_rules import position


class PortableStub:
    def predict(self, _):
        return (0.5, 0.2, 0.3)


class C3PilotTests(unittest.TestCase):
    def test_terminal_label_is_relative_to_each_saved_root(self):
        self.assertEqual(label(1, 1), [1, 0, 0])
        self.assertEqual(label(1, -1), [0, 1, 0])
        self.assertEqual(label(-1, 1), [0, 1, 0])
        self.assertEqual(label(-1, -1), [1, 0, 0])
        for side in (1, -1):
            self.assertEqual(label(0, side), [0, 0, 1])

    def test_root_conversion_of_proven_win_loss_and_draw(self):
        cases = ((position({10: 1, 62: -1}), 1.0), (position({0: 1, 52: -1}), -1.0),
                 (position({0: 1, 62: -1}, ply=399, no_capture=199), 0.0))
        for state, expected in cases:
            result = search(state, lambda _: 0.3, max_depth=2).to_dict()
            actual, kind, error = search_target(state.to_dict(), result, PortableStub())
            self.assertEqual((actual, kind, error), (expected, 'terminal', 0.0))

    def test_completed_root_remains_valid_after_later_layer_hits_budget(self):
        state = initial_position()
        first = search(state, lambda _: 0.3, max_depth=1)
        result = search(state, lambda _: 0.3, max_nodes=first.nodes + 1).to_dict()
        self.assertEqual(result['stop_reason'], 'node_budget')
        target, kind, _ = search_target(state.to_dict(), result, PortableStub())
        self.assertAlmostEqual(target, -0.3)
        self.assertEqual(kind, 'value')
        forged = copy.deepcopy(result)
        forged['value'] = 0.1
        with self.assertRaises(ValueError):
            search_target(state.to_dict(), forged, PortableStub())
        zero_depth = search(state, lambda _: 0.3, max_nodes=1).to_dict()
        with self.assertRaises(ValueError):
            search_target(state.to_dict(), zero_depth, PortableStub())

    def test_engineering_stop_cannot_supply_draw(self):
        log = Game(initial_position()).to_dict()
        task = {'players': ['R0', 'R0']}
        record = {'assignment': task, 'status': 'batch_stop', 'log': log, 'turns': []}
        audit_record(record, task, log, {'R0': PortableStub()})
        record['status'] = 'terminal'
        with self.assertRaises(ValueError):
            audit_record(record, task, log, {'R0': PortableStub()})

    def test_objectives_and_common_sample_stream(self):
        logits = torch.zeros((1, 3), requires_grad=True)
        y = torch.tensor([[1.0, 0.0, 0.0]])
        c1, _ = losses(logits, y)
        ce, mse = losses(logits, y, torch.tensor([0.5]))
        self.assertEqual(float(ce.detach()), float(c1.detach()))
        self.assertAlmostEqual(float(mse.detach()), 0.25)
        self.assertFalse(torch.equal(torch.autograd.grad(c1, logits, retain_graph=True)[0],
                                     torch.autograd.grad(0.5 * ce + 0.5 * mse, logits)[0]))
        rows = [{'group_id': 'a', 'game_id': 'g1'}, {'group_id': 'b', 'game_id': 'g2'}]
        cfg = {'steps': 4, 'batch_size': 8}
        self.assertTrue(torch.equal(batches(rows, cfg, 1, False), batches(rows, cfg, 1, False)))

    def test_expanded_rollout_matches_each_opponent_by_color(self):
        settings = {'opponent_games': {'H0': 4, 'H128': 2, 'Pure512': 2}, 'opening_count': 8, 'nodes': 768}
        tasks = rollout_inventory(settings, 1729)
        self.assertEqual({task['opening'] for task in tasks}, set(range(8)))
        self.assertEqual(Counter((task['opponent'], task['swap']) for task in tasks),
                         {('H0', 0): 2, ('H0', 1): 2, ('H128', 0): 1, ('H128', 1): 1,
                          ('Pure512', 0): 1, ('Pure512', 1): 1})
        self.assertTrue(all(task['players'][task['swap']] == 'H0' for task in tasks))

    def test_expanded_score_keeps_color_pairs_together(self):
        settings = {'opening_count': 2, 'native_opening_count': 1, 'nodes': 960, 'bootstrap_samples': 100}
        tasks = evaluation_inventory(settings, 1729)
        entries = [{'assignment': task, 'result': {'winner': 1, 'reason': 'den'}} for task in tasks]
        complete, result = summarize_games(entries, settings, 1729, len(tasks))
        self.assertTrue(complete)
        self.assertTrue(all(pair['score_fraction'] == 0.5 for pair in result.values()))
        self.assertFalse(summarize_games(entries[:-1], settings, 1729, len(tasks))[0])
