"""E2a records and workers must not weaken the historical verification boundary."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.engine_root_trial import (ARMS, compare_fixed, expected_identity, invoke,
                                           load_record, save_record, summarize_games, TrialRunner, DEFAULT)


class RootTrialTests(unittest.TestCase):
    def test_backend_configuration_does_not_modify_legacy_runner(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / 'config.json'
            config.write_text(json.dumps({**DEFAULT.CFG, 'out': 'artifacts/runs/engine-search/test-isolated'}))
            runner = TrialRunner(config)
            runner.ARMS = ('parent', 'candidate')
            runner.worker_module = 'independent_worker'
            self.assertEqual(runner.BASE.name, 'test-isolated')
            self.assertEqual(DEFAULT.BASE.name, 'e2a-v1')
            self.assertEqual(DEFAULT.ARMS, ARMS)
            self.assertEqual(DEFAULT.worker_module, 'jungle_nnue.engine_root_trial')

    def test_fixed_checks_include_table_counters_and_iteration_pv(self):
        a = dict(completed_depth=1, value=.25, move=[1, 2], pv=[[1, 2]], nodes=3,
                 evaluations=2, stop_reason='node_budget', tt_entries=2,
                 iterations=[dict(depth=1, value=.25, nodes=3, pv=[[1, 2]], seconds=.1)], seconds=.1)
        b = deepcopy(a); b['seconds'] = .01; b['iterations'][0]['seconds'] = .01
        self.assertEqual(compare_fixed(a, b), 0.)
        for field, value in (('completed_depth', 0), ('tt_entries', 1), ('pv', [[1, 3]])):
            changed = deepcopy(b); changed[field] = value
            with self.assertRaises(ValueError):
                compare_fixed(a, changed)
        changed = deepcopy(b); changed['iterations'][0]['nodes'] = 2
        with self.assertRaises(ValueError):
            compare_fixed(a, changed)

    def test_worker_affinity_native_identity_and_exact_root_coverage(self):
        protocol = dict(models=dict(M1=dict(source=dict(sha256='model'), artifact=dict(sha256='artifact'))),
                        build=dict(library_sha256='library'))
        identity = expected_identity(protocol, 'M1')
        good = dict(affinity=[2], identities=dict(M1=identity), results=[dict(root=4), dict(root=5)])
        with patch('jungle_nnue.engine_root_trial.request', return_value=good):
            self.assertEqual(invoke('roots', [4, 5], 2, 'protocol', protocol), good)
        bad = deepcopy(good); bad['identities']['M1']['library_sha256'] = 'other'
        bad_cpu = {**good, 'affinity': [4]}
        bad_roots = {**good, 'results': [dict(root=4), dict(root=4)]}
        for item in (bad, bad_cpu, bad_roots):
            with patch('jungle_nnue.engine_root_trial.request', return_value=item):
                with self.assertRaises(ValueError):
                    invoke('roots', [4, 5], 2, 'protocol', protocol)

    def test_record_tampering_and_pair_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'record.json'
            save_record(path, dict(root=7), 'frozen')
            self.assertEqual(load_record(path, 'frozen')['root'], 7)
            with self.assertRaises(ValueError):
                load_record(path, 'other')
            changed = json.loads(path.read_text()); changed['root'] = 8
            path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                load_record(path, 'frozen')
        records = []
        for i, score in enumerate((1., 0., .5, .5)):
            records.append(dict(opening_family=i//2, score_native=score, sides=list(ARMS)[::(-1 if i % 2 else 1)],
                                log=dict(result=dict(reason='den')), turns=[dict(arm=a, result=dict(completed_depth=3), elapsed=.35) for a in ARMS]))
        summary = summarize_games(records, [0, 1], [])
        self.assertEqual((summary['score'], summary['wins'], summary['draws'], summary['losses']), (.5, 1, 2, 1))
        self.assertEqual(summary['ci95'], [.5, .5])
        self.assertEqual(summary['by_colour'], dict(black=.25, white=.75))
