"""Selection identity, foreign receipts and fixed comparison budget risks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.relation_misty import (SCHEMA, TIME_SCHEMA, TERRAIN, MODES, LIMITS, TIERS,
    relation_players, load_relation_models, validate_protocol, timed_openings)
from jungle_nnue.engine.game import Game
from jungle_nnue.restart_matches import make_openings, _family


def training():
    trials = []
    for mode in ('none', 'full', 'dedup', 'relative', 'terrain'):
        for condition in ('N', 'C10', 'C100'):
            for seed in (1729, 1730, 1731):
                trials.append({'mode': mode, 'data_condition': condition, 'seed': seed,
                    'selected_step': 768, 'spec': {'hidden': 128, 'mode': mode, 'mirror': True},
                    'binding': {'mode': mode, 'condition': condition, 'seed': seed, 'step': 768},
                    'path': f'{mode}-{condition}-{seed}.json', 'sha256': 'a' * 64,
                    'selected_sha256': 'b' * 64})
    return {'schema': 'jungle-relation-training-result-v1', 'trials': trials}


class RelationMistyTests(unittest.TestCase):
    def test_selected_models_require_complete_unique_training_and_correct_binding(self):
        result = training(); players = relation_players(result)
        self.assertEqual(set(players), {'P-C100-seed1729', 'PT-full-C100-seed1729',
                                       'PT-terrain-C100-seed1729'})
        for change in ('missing', 'duplicate', 'binding', 'spec'):
            bad = copy.deepcopy(result)
            selected = next(t for t in bad['trials'] if t['mode'] == 'terrain'
                            and t['data_condition'] == 'C100' and t['seed'] == 1729)
            if change == 'missing': bad['trials'].pop()
            elif change == 'duplicate': bad['trials'][-1] = bad['trials'][0]
            elif change == 'binding': selected['binding']['seed'] = 1731
            else: selected['spec']['mirror'] = False
            with self.assertRaises(ValueError): relation_players(bad)

    def test_foreign_verification_is_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); result = training()
            (root / 'training.json').write_text(json.dumps(result))
            (root / 'verified.json').write_text(json.dumps({
                'passed': True, 'trajectories': 45, 'training_result_sha256': 'c' * 64}))
            cfg = {'players': relation_players(result)}
            for key, file in [('training_result', 'training.json'),
                              ('training_verification', 'verified.json')]:
                cfg[key] = {'path': file, 'sha256': sha256_file(root / file)}
            with self.assertRaisesRegex(ValueError, 'matching verified frozen'):
                load_relation_models(root, cfg)

    def test_comparison_cannot_change_seed_tier_search_or_batch_size(self):
        cfg = {'schema': SCHEMA, 'opening_count': 2, 'opening_plies': 16,
               'students': {name + '-C100-seed1729': {
                   'model': name + '-C100-seed1729', 'search': 'optimized', 'limits': LIMITS}
                   for name in MODES.values()}, 'tiers': TIERS, 'noise': 0, 'seed': 1729,
               'referee': 'jungle-scoring0-draw-none-v1:400/200/NONE', 'den_extension': False,
               'match_seconds': 900, 'max_nodes': 200000000, 'artifact_bytes': 100000000,
               'probe_seconds': 90, 'verification_seconds': 300}
        validate_protocol(cfg)
        for change in ('seed', 'tier', 'time', 'count', 'extension'):
            bad = copy.deepcopy(cfg)
            if change == 'seed': bad['seed'] = 1730
            elif change == 'tier': bad['tiers']['Misty-D2']['depth'] = 3
            elif change == 'time': bad['students']['P-C100-seed1729']['limits']['time_limit'] = .2
            elif change == 'count': bad['opening_count'] = 4
            else: bad['den_extension'] = True
            with self.assertRaises(ValueError): validate_protocol(bad)

    def test_one_second_protocol_keeps_old_budget_and_model_inventory_separate(self):
        cfg = {'schema': TIME_SCHEMA, 'opening_count': 4, 'paired_opening_count': 2,
               'opening_plies': 16, 'opening_seed': 73151262,
               'students': {TERRAIN: {'model': TERRAIN, 'search': 'optimized',
                                     'limits': {**LIMITS, 'time_limit': 1.}}},
               'tiers': TIERS, 'noise': 0, 'seed': 1729, 'den_extension': False,
               'referee': 'jungle-scoring0-draw-none-v1:400/200/NONE',
               'match_seconds': 7200, 'max_nodes': 2000000000, 'artifact_bytes': 300000000,
               'probe_seconds': 90, 'verification_seconds': 300,
               'timing_baseline': {k: {} for k in ('result', 'verification', 'openings')}}
        validate_protocol(cfg)
        for change in ('old_schema', 'time', 'extra_model', 'opponent', 'paired', 'budget'):
            bad = copy.deepcopy(cfg)
            if change == 'old_schema': bad['schema'] = SCHEMA
            elif change == 'time': bad['students'][TERRAIN]['limits']['time_limit'] = .1
            elif change == 'extra_model': bad['students']['P-C100-seed1729'] = bad['students'][TERRAIN]
            elif change == 'opponent': bad['tiers']['Misty-T100']['movetime'] = 1000
            elif change == 'paired': bad['paired_opening_count'] = 4
            else: bad['match_seconds'] = 7201
            with self.assertRaises(ValueError): validate_protocol(bad)

    def test_paired_prefixes_are_preserved_while_fresh_prefixes_exclude_old_play(self):
        cfg = {'opening_seed': 73151262, 'opening_count': 4, 'opening_plies': 16}
        previous = make_openings({**cfg, 'opening_seed': 73151260, 'opening_count': 2})
        historical = Game.replay(previous['games'][0]['log'])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); path = root / 'old.json'
            path.write_text(json.dumps({'log': historical.to_dict()}))
            source = {'path': 'old.json', 'sha256': sha256_file(path)}
            with patch('jungle_nnue.engine.relation_misty.timing_baseline',
                       return_value=({'games': [source]}, {}, previous)):
                out = timed_openings(root, cfg, set())
                self.assertEqual(out['games'][:2], previous['games'])
                self.assertEqual(len(out['games']), 4)
                old_families = {_family(p) for item in previous['games']
                                for p in Game.replay(item['log']).positions[9:]}
                fresh_families = {_family(p) for item in out['games'][2:]
                                  for p in Game.replay(item['log']).positions[9:]}
                self.assertFalse(old_families.intersection(fresh_families))
                path.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'bound file changed'):
                    timed_openings(root, cfg, set())


if __name__ == '__main__':
    unittest.main()
