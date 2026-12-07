"""Human-play boundaries; synthetic evaluator, no real models or native teacher."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position, legal_moves
from jungle_nnue.engine.search import SearchResult
from jungle_nnue.playground import Conflict, Playground
from jungle_nnue.playground_agent import compact_state

MODEL = 'P-H128-R10-seed1729'


class Dummy:
    def __call__(self, position):
        return .2

    def probabilities(self, position):
        return .6, .1, .3


class NativeDummy:
    kind = 'native_misty'
    limits = {'depth': 2, 'movetime': 0, 'nodes': 200000}

    def __init__(self, fail=False, resign=False):
        self.calls = []; self.fail = fail; self.resign = resign

    def choose(self, game, folder):
        self.calls.append(game.to_dict())
        if self.fail: return {'resigned': False, 'move': [0, 62]}
        folder.mkdir(parents=True)
        (folder / 'response.json').write_text('{}')
        move = None if self.resign else legal_moves(game.position)[0].to_list()
        return {'move': move, 'completed_depth': None, 'nodes': None, 'value': None,
                'seconds': .01, 'pv': [] if move is None else [move],
                'resigned': self.resign, 'stop_reason': 'native_reply'}


class PlaygroundTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.service = Playground(self.root, loader=lambda name: Dummy())

    def new(self, **kwargs):
        return self.service.new({'model': MODEL, 'human_side': 1, 'depth': 2, **kwargs})

    def test_native_read_is_idle_and_history_undo_revision_are_preserved(self):
        opponent = NativeDummy(); self.service.loader = lambda name: opponent
        initial = self.new(model='Misty-D2')
        self.assertIsNone(initial['human_wld'])
        self.assertEqual(initial['search_mode'], 'native')
        self.service.state_by_id(initial['id']); self.assertEqual(opponent.calls, [])
        moved = self.service.move({'id': initial['id'], 'revision': 0, 'move': initial['legal_moves'][0]})
        reply = self.service.ai({'id': initial['id'], 'revision': moved['revision']})
        self.assertEqual(len(opponent.calls[0]['moves']), 1)
        self.assertEqual(reply['position']['ply'], 2)
        self.assertIsNone(compact_state(reply)['search']['value'])
        export = self.service.export(initial['id'])
        self.assertEqual(export['decisions'][-1]['actor'], 'native')
        self.assertTrue((self.root / export['decisions'][-1]['evidence']['path']).is_file())
        with self.assertRaises(Conflict): self.service.ai({'id': initial['id'], 'revision': 1})
        undo = self.service.undo({'id': initial['id'], 'revision': 2})
        self.assertEqual(undo['position'], initial['position'])

    def test_native_illegal_move_cannot_change_game_or_revision(self):
        self.service.loader = lambda name: NativeDummy(fail=True)
        state = self.new(model='Misty-D2', human_side=-1)
        with self.assertRaisesRegex(ValueError, '非法着'):
            self.service.ai({'id': state['id'], 'revision': 0})
        self.assertEqual(self.service.state_by_id(state['id']), state)

    def test_native_surrender_is_separate_from_board_result_and_can_be_undone(self):
        self.service.loader = lambda name: NativeDummy(resign=True)
        initial = self.new(model='Dandelion-V201-root64', human_side=-1)
        state = self.service.ai({'id': initial['id'], 'revision': 0})
        self.assertEqual(state['position'], initial['position'])
        self.assertEqual(state['result'], {'winner': -1, 'reason': 'teacher_resignation'})
        self.assertFalse(state['needs_ai'])
        self.assertTrue(state['can_undo'])
        export = self.service.export(initial['id'])
        self.assertIsNone(Game.replay(export['log']).to_dict()['result'])
        self.assertEqual(export['resignation']['side'], 1)
        with self.assertRaises(ValueError): self.service.ai({'id': state['id'], 'revision': 1})
        undo = self.service.undo({'id': state['id'], 'revision': 1})
        self.assertIsNone(undo['result']); self.assertTrue(undo['needs_ai'])

    def test_illegal_and_duplicate_moves_cannot_advance_the_game(self):
        state = self.new(); payload = {'id': state['id'], 'revision': 0}
        with self.assertRaises(ValueError):
            self.service.move({**payload, 'move': [0, 62]})
        self.assertEqual(self.service.sessions[state['id']].game.position.ply, 0)
        legal = state['legal_moves'][0]
        moved = self.service.move({**payload, 'move': legal})
        self.assertEqual(moved['position']['ply'], 1)
        self.assertEqual(moved['human_wld'], [.1, .6, .3])
        with self.assertRaises(Conflict):
            self.service.move({**payload, 'move': legal})
        with self.assertRaisesRegex(ValueError, '不是你的回合'):
            self.service.move({'id': state['id'], 'revision': 1, 'move': moved['legal_moves'][0]})

    def test_ai_and_undo_restore_exact_position_and_export_history(self):
        initial = self.new(); key = initial['id']
        moved = self.service.move({'id': key, 'revision': 0, 'move': initial['legal_moves'][0]})
        reply = self.service.ai({'id': key, 'revision': moved['revision']})
        self.assertEqual(reply['position']['ply'], 2)
        self.assertFalse(reply['needs_ai'])
        self.assertEqual(reply['last_search']['completed_depth'], 2)
        restored = self.service.undo({'id': key, 'revision': reply['revision']})
        self.assertEqual(restored['position'], initial['position'])
        self.assertEqual(restored['history'], [])
        archive = json.loads((self.root / 'artifacts/runs/playground' / (key + '.json')).read_text())
        self.assertEqual(Game.replay(archive['log']).position.to_dict(), initial['position'])
        self.assertFalse(archive['formal_experiment'])

    def test_replay_branch_preserves_history_and_blocks_crossing_branch_boundary(self):
        game = Game(initial_position())
        for _ in range(4):
            game.push(legal_moves(game.position)[0])
        path = self.root / 'artifacts/runs/dandelion-matches/v1'; path.mkdir(parents=True)
        saved = path / 'game.json'
        saved.write_text(json.dumps({'log': game.to_dict(), 'result': {'winner': 1, 'reason': 'teacher_resignation'},
            'black': MODEL, 'white': 'Dandelion'}))
        row = {'id': 'saved', 'path': saved.relative_to(self.root).as_posix(), 'sha256': sha256_file(saved),
            'condition': 'P-H128-R10', 'seed': 1729, 'swap': 0, 'opening_index': 0,
            'complete': True, 'result': {'winner': 1, 'reason': 'teacher_resignation'}, 'turns': 0, 'student': MODEL}
        (path / 'partial.json').write_text(json.dumps({'games': [row]}))
        state = self.new(replay_id='saved', replay_index=3, search_mode='time', think_time_ms=3000)
        self.assertEqual(state['human_side'], -1)
        self.assertEqual(state['position'], game.positions[3].to_dict())
        self.assertEqual(len(state['history']), 3)
        self.assertEqual(state['think_time_ms'], 3000)
        self.assertEqual(self.service.export(state['id'])['origin'], {'replay': 'saved', 'index': 3})
        with self.assertRaisesRegex(ValueError, '开局位置'):
            self.service.undo({'id': state['id'], 'revision': 0})
        saved.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.service.replay('saved')

    def test_ai_first_and_invalid_settings(self):
        state = self.new(human_side=-1)
        self.assertTrue(state['needs_ai'])
        self.assertEqual(state['human_wld'], [.1, .6, .3])
        moved = self.service.ai({'id': state['id'], 'revision': 0})
        self.assertEqual(moved['position']['ply'], 1)
        self.assertFalse(moved['can_undo'])
        with self.assertRaises(ValueError):
            self.service.undo({'id': state['id'], 'revision': moved['revision']})
        for changes in ({'depth': 64}, {'human_side': True}, {'model': '../../weights'}):
            with self.assertRaises(ValueError):
                self.new(**changes)

    def test_time_mode_rejects_invalid_budgets_before_creating_sessions(self):
        self.assertEqual(self.service.options()['think_times_ms'], [100, 500, 1000, 3000])
        for value in (True, 1000., '1000', 0, 10000, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, '思考时间'):
                self.new(search_mode='time', think_time_ms=value)
        with self.assertRaisesRegex(ValueError, '固定层数或按时'):
            self.new(search_mode='arbitrary')
        self.assertEqual(self.service.sessions, {})

    def test_time_mode_plays_completed_iteration_and_exports_actual_budget(self):
        initial = self.new(human_side=-1, search_mode='time', think_time_ms=500)
        key = initial['id']; move = legal_moves(self.service.sessions[key].game.position)[0]
        result = SearchResult(move, .2, 1, 99, 80, .503, 'time_budget', (move,))
        with patch('jungle_nnue.playground.optimized_search', return_value=result) as timed, \
                patch('jungle_nnue.playground.search') as legacy:
            reply = self.service.ai({'id': key, 'revision': 0})
        legacy.assert_not_called()
        self.assertEqual(timed.call_args.kwargs,
                         {'max_depth': 64, 'max_nodes': 2000000, 'time_limit': .5})
        self.assertEqual(reply['position']['ply'], 1)
        self.assertEqual(reply['last_search']['completed_depth'], 1)
        self.assertEqual(reply['last_search']['think_time_ms'], 500)
        archive = json.loads((self.service.archive / (key + '.json')).read_text())
        self.assertEqual(archive['search_mode'], 'time')
        self.assertEqual(archive['think_time_ms'], 500)
        self.assertEqual(archive['limits'], timed.call_args.kwargs)
        self.assertEqual(archive['search_algorithm'], 'optimized_iterative_alpha_beta_pv_tt_v1')
        self.assertEqual(archive['decisions'][0]['search_algorithm'], archive['search_algorithm'])
        self.assertEqual(archive['decisions'][0]['limits'], archive['limits'])

    def test_time_mode_zero_completed_iterations_cannot_advance_position(self):
        initial = self.new(human_side=-1, search_mode='time', think_time_ms=100)
        key = initial['id']; move = legal_moves(self.service.sessions[key].game.position)[0]
        result = SearchResult(move, None, 0, 1, 0, .101, 'time_budget', (move,))
        with patch('jungle_nnue.playground.optimized_search', return_value=result), \
                self.assertRaisesRegex(ValueError, '未完成一层'):
            self.service.ai({'id': key, 'revision': 0})
        session = self.service.sessions[key]
        self.assertEqual(session.game.position.to_dict(), initial['position'])
        self.assertEqual(session.revision, 0)
        self.assertEqual(session.decisions, [])

    def test_legacy_depth_modes_keep_algorithm_limits_and_depth_two_gate(self):
        for depth in (2, 4):
            initial = self.new(human_side=-1, depth=depth)  # No search_mode: old clients.
            key = initial['id']; move = legal_moves(self.service.sessions[key].game.position)[0]
            result = SearchResult(move, .2, 1, 99, 80, .503, 'time_budget', (move,))
            with patch('jungle_nnue.playground.search', return_value=result) as legacy, \
                    patch('jungle_nnue.playground.optimized_search') as timed:
                if depth == 2:
                    with self.assertRaisesRegex(ValueError, '未完成两层'):
                        self.service.ai({'id': key, 'revision': 0})
                else:
                    reply = self.service.ai({'id': key, 'revision': 0})
                    self.assertEqual(reply['last_search']['search_algorithm'], 'legacy_iterative_alpha_beta_v1')
            timed.assert_not_called()
            self.assertEqual(legacy.call_args.kwargs, {'max_depth': depth, 'max_nodes': 250000,
                                                       'time_limit': 10 if depth == 2 else 1})
            self.assertEqual(initial['search_mode'], 'depth')
            self.assertIsNone(initial['think_time_ms'])


if __name__ == '__main__':
    unittest.main()
