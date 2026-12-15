"""Fixed samples, reserve order, request limits and confidence boundaries."""
from copy import deepcopy
import unittest

from jungle_nnue.engine_acc_confirm import classify_ci, include_pairs, parse_message


class ConfirmationTests(unittest.TestCase):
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
