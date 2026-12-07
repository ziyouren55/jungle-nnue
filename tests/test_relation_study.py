"""Study-specific independent risks: support counting and metric weights."""
import math
import unittest

import numpy as np
import torch

from jungle_nnue.relation_study import coverage
from jungle_nnue.relation_study_evaluation import independent_metrics


class RelationStudyTests(unittest.TestCase):
    def test_component_mass_and_cross_entropy_have_analytic_reference(self):
        rows = [{"group_id": "a", "weight": 1., "target_wld": [1., 0., 0.]},
                {"group_id": "a", "weight": 3., "target_wld": [1., 0., 0.]},
                {"group_id": "b", "weight": 99., "target_wld": [1., 0., 0.]}]
        p = np.asarray([[.25, .5, .25], [.5, .25, .25], [.8, .1, .1]])
        expected = (-.25 * math.log(.25) - .75 * math.log(.5) - math.log(.8)) / 2
        actual = independent_metrics(rows, p)
        self.assertAlmostEqual(actual["teacher_cross_entropy"], expected, places=14)
        self.assertEqual(actual["teacher_entropy"], 0.)
        self.assertAlmostEqual(actual["teacher_kl"], expected, places=14)

    def test_view_occurrences_differ_from_component_support_and_masked_zero(self):
        rows = {"natural": [{"group_id": "a", "weight": 1.}, {"group_id": "a", "weight": 1.},
                             {"group_id": "b", "weight": 1.}],
                "dev": [{"group_id": "x", "weight": 1.}, {"group_id": "x", "weight": 1.},
                        {"group_id": "y", "weight": 1.}]}
        def pack(ids):
            ids = torch.tensor(ids, dtype=torch.long).reshape(3, 2, 1)
            mask = (ids != 0).float()
            return (ids, mask, torch.zeros(3, 17)), torch.zeros(3, 3), torch.ones(3)
        data = {"natural": pack([1008, 0, 1008, 0, 1008, 0]),
                "dev": pack([1009, 0, 1008, 0, 1008, 0])}
        actual = coverage(rows, data, "full", "N")
        self.assertEqual(actual["view_occurrence_support_bins"]["2-5"], 1)
        self.assertEqual(actual["component_support_bins"]["2-5"], 1)
        self.assertEqual(actual["dev_rows_with_unseen_t"], 1)
        self.assertEqual(actual["dev_component_equal_unseen_fraction"], .25)
        empty = {k: pack([0] * 6) for k in data}
        none = coverage(rows, empty, "none", "N")
        self.assertEqual(none["seen_t_rows"], 0)
        self.assertEqual(none["dev_rows_with_unseen_t"], 0)


if __name__ == "__main__":
    unittest.main()
