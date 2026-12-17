import json
import os
from pathlib import Path
import unittest
from unittest.mock import Mock

from jungle_nnue.engine.benchmark import signature
from jungle_nnue.engine.mode_search import ModeSearch
from jungle_nnue.engine.native_simd import ABI
from jungle_nnue.engine.profiles import SearchProfile, match_binding
from jungle_nnue.engine.rules import Position, initial_position
from jungle_nnue.engine.verification import replay
from jungle_nnue.engine_modes import frozen_runner
from jungle_nnue.playground import Playground


class Profiles(unittest.TestCase):
    def setUp(self):
        self.p = initial_position()
        self.identity = dict(search_abi=ABI, history_enabled=True, den_enabled=True,
                             simd_backend='avx2', library_sha256='a')
        self.engine = Mock(identity=self.identity)
        self.profile = SearchProfile('eval', nodes=768)
        self.runner = ModeSearch(self.profile, self.engine, self.identity)

    def test_budgets(self):
        for purpose, opts in [
            ('other', dict(nodes=1)), ('eval', {}), ('eval', dict(nodes=True)),
            ('play', dict(nodes=12)), ('collect', dict(time_ms=10)),
            ('eval', dict(nodes=20, time_ms=10)), ('collect', dict(nodes=1, seed=0)),
            ('eval', dict(policy='c14-near', nodes=8192, seed=1)),
            ('collect', dict(policy='c14-near', nodes=8192)),
            ('collect', dict(policy='c14-near', nodes=768, seed=0)),
            ('eval', dict(nodes=768, backend='python'))]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                SearchProfile(purpose, **opts)
        for payload in ({'purpose':'collect'}, {'policy':'c14-near'}, {'nodes':8192}):
            with self.assertRaises(ValueError):
                Playground.new(None, payload)

    def test_restore(self):
        data = self.profile.as_dict()
        self.assertEqual(SearchProfile.restore(data), self.profile)
        data['limits']['max_nodes'] += 1
        with self.assertRaises(ValueError):
            SearchProfile.restore(data)

    def test_pair(self):
        def bind(other, **kwargs):
            return match_binding(self.runner, other, rules=self.p.rules, revision='test', **kwargs)
        saved = bind(self.runner)
        self.assertEqual(bind(self.runner, previous=saved), saved)
        for purpose in ('eval', 'collect'):
            other = ModeSearch(SearchProfile(purpose, nodes=3072), self.engine, self.identity)
            with self.assertRaises(ValueError):
                bind(other)
        saved['settings']['revision'] = 'changed'
        with self.assertRaises(ValueError):
            bind(self.runner, previous=saved)

    def test_fail_closed(self):
        with self.assertRaises(InterruptedError):
            self.runner.decide(self.p, cancel=lambda: True)
        self.engine.search.assert_not_called()
        self.engine.search.return_value.to_dict.return_value = dict(stop_reason='node_budget', completed_depth=0)
        with self.assertRaises(ValueError):
            self.runner.decide(self.p)
        self.engine.identity = dict(self.identity, source_sha256='other')
        with self.assertRaises(ValueError):
            self.runner.decide(self.p)


@unittest.skipUnless(os.getenv('CHECK_C14') == '1', 'requires local C14 records and AVX2')
class FrozenRecords(unittest.TestCase):
    def data(self, stage, index):
        path = Path(f'artifacts/runs/rl-c14/{stage}-v1/game-{index:03}.json')
        data = json.loads(path.read_text())['data']
        states = replay(data['log'])
        return states[-1-len(data['turns']):-1], data['turns']

    def test_budget(self):
        for i in range(6):
            states, turns = self.data('budget', i)
            for state, turn in zip(states[:2], turns[:2], strict=True):
                name = turn['actor']
                n = (768, 3072, 8192)[i//2] if name == 'M1' else 3072
                for purpose in ('collect', 'eval'):
                    with self.subTest(i=i, name=name, purpose=purpose), frozen_runner(
                            Path.cwd(), SearchProfile(purpose, nodes=n), name) as (_, decide):
                        decision = decide(Position.from_dict(state))
                        self.assertEqual(signature(turn['result']), signature(decision['main']['result']))
                        self.assertEqual(turn['result']['move'], decision['move'])

    def test_both_weights_all_budgets(self):
        from jungle_nnue import playground_simd as assets
        root = Path.cwd()
        protocol = assets.frozen_binding(root)
        position = Position.from_dict(self.data('budget', 0)[0][0])
        for name in ('H0', 'M1'):
            model = assets.evaluator(root, protocol, name)
            try:
                original = assets.NativeSimdSearcher(model)
                for n in (768, 3072, 8192):
                    expected = signature(original.search(position, max_nodes=n).to_dict())
                    for purpose in ('collect', 'eval'):
                        with frozen_runner(root, SearchProfile(purpose, nodes=n), name) as (_, decide):
                            self.assertEqual(expected, signature(decide(position)['main']['result']))
            finally:
                model.close()

    def test_changed_move(self):
        states, turns = self.data('explore', 3)
        profile = SearchProfile('collect', nodes=8192, policy='c14-near', seed=74201)
        with frozen_runner(Path.cwd(), profile, 'M1') as (_, decide):
            decision = decide(Position.from_dict(states[19]), game_id=3, offset=19)
        self.assertTrue(decision['exploration']['take'])
        self.assertEqual(turns[19]['move'], decision['move'])
        self.assertNotEqual(decision['move'], decision['main']['result']['move'])
        self.assertEqual(signature(turns[19]['main']['result']), signature(decision['main']['result']))
