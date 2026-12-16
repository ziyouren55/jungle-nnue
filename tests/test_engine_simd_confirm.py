"""Fixed samples, reserve order, request limits and confidence boundaries."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from jungle_nnue.engine_simd_confirm import Confirmation, classify_ci, include_pairs, parse_message
from jungle_nnue.engine.native_terra import digest


class ConfirmationTests(unittest.TestCase):
    def test_verify_validates_envelope_then_compares_payload(self):
        with TemporaryDirectory() as folder:
            runner = object.__new__(Confirmation)
            runner.BASE = Path(folder)
            runner.CFG = dict(cores=[0],model='M1')
            protocol = runner.BASE/'protocol.json'
            protocol.write_text('{}')
            identity = digest(protocol.read_bytes())
            expected = dict(accepted=[0],rejected=[],valid_games=2,score=.75)
            runner.save_record(runner.BASE/'summary.json',expected,identity)
            for index,score in enumerate((1.,.5)):
                item = dict(id=index,score_native=score,overlap=False,affinity=[0],
                            lane=dict(cpu=0,started=2*index+1,finished=2*index+2))
                runner.save_record(runner.BASE/f'game-{index:03}.json',item,identity)
            (runner.BASE/'games.csv').write_text('id,score_native\n0,1.0\n1,0.5\n')
            runner.check_protocol = Mock(return_value={})
            runner.load = Mock(return_value=({}, {}, {'M1':object()}, 0))
            runner.validate_game = Mock(return_value=False)
            runner.summarize_confirmation = Mock(return_value=expected)
            with redirect_stdout(io.StringIO()):
                runner.verify()
            runner.summarize_confirmation.return_value = {**expected,'score':.5}
            with self.assertRaisesRegex(ValueError,'confirmation statistics differ'):
                runner.verify()
            item = json.loads((runner.BASE/'summary.json').read_text())
            item['score'] = .5
            (runner.BASE/'summary.json').write_text(json.dumps(item))
            with self.assertRaisesRegex(ValueError,'checksum or identity'):
                runner.verify()

    def test_paired_collision_replacement_does_not_depend_on_outcome(self):
        records={i:dict(id=i,overlap=(i==3),score_native=1.) for i in range(8)}
        accepted,rejected=include_pairs(records,range(3),[],[],3)
        self.assertEqual((accepted,rejected),([0,2],[1]))
        self.assertEqual(include_pairs(records,[3],accepted,rejected,3),([0,2,3],[1]))
        for row in records.values(): row['score_native']=0.
        self.assertEqual(include_pairs(records,range(3),[],[],3),([0,2],[1]))
        bad=deepcopy(records); bad[1]['id']=0
        with self.assertRaises(ValueError):include_pairs(bad,[0],[],[],3)
        with self.assertRaises(ValueError):include_pairs(records,[3],[0,2,5],[],3)

    def test_expanded_game_ids_and_strict_cpu_identity(self):
        message=dict(id=255,cpu=2,identity='frozen')
        self.assertEqual(parse_message(message,[0,2],128,'frozen'),message)
        for changes in (dict(id=256),dict(id=True),dict(cpu=True),dict(cpu=4),dict(identity='other')):
            with self.assertRaises(ValueError):parse_message({**message,**changes},[0,2],128,'frozen')

    def test_confidence_direction_and_noninferiority_do_not_confuse_boundaries(self):
        self.assertEqual(classify_ci([.51,.62],.05)['direction'],'improvement')
        self.assertEqual(classify_ci([.35,.49],.05)['direction'],'regression')
        self.assertEqual(classify_ci([.5,.6],.05)['direction'],'undetermined')
        result=classify_ci([.46,.57],.05)
        self.assertEqual(result['direction'],'undetermined')
        self.assertTrue(result['noninferior_5pp'])
        self.assertAlmostEqual(result['degradation_upper95_pp'],4)
        self.assertFalse(classify_ci([.45,.57],.05)['noninferior_5pp'])

class ModelSelectionTests(unittest.TestCase):
    def test_h0_confirmation_keeps_separate_config_and_identity(self):
        from jungle_nnue.engine_simd_confirm import ROOT
        a=Confirmation(ROOT/'configs/experiments/engine-search/e6-m1.json')
        b=Confirmation(ROOT/'configs/experiments/engine-search/e6-h0.json')
        self.assertEqual((a.CFG['model'],b.CFG['model']),('M1','H0'))
        self.assertNotEqual(a.BASE,b.BASE)
        self.assertIn('artifacts/runs/engine-search/e6-m1-v1',b.CFG['exclude'])
        self.assertEqual(a.ARMS,b.ARMS)
