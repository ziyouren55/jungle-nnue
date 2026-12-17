import copy
import unittest
from jungle_nnue.c17_short_train import matched_plan, unprotected_holdout, ARMS


class MatchedPreparationTests(unittest.TestCase):
    def setUp(self):
        self.roots = [dict(id=i, split="heldout" if i % 4 == 3 else "fit",
                           position=dict(ply=i), board_family=str(i), source_family=i//8, family=i//8)
                      for i in range(512)]
        self.pools = {arm: [dict(root=r["id"], state=r["position"], family=r["board_family"],
                                 source_family=r["source_family"], target=[1.,0.,0.])
                            for r in self.roots if r["split"] == "fit"] for arm in ARMS}
        self.anchors = [["a", "b", "c", "d"] for _ in range(24)]
        self.control = [[str(i) for i in range(16)] for _ in range(24)]

    def test_all_fit_roots_once_with_shared_teacher_control(self):
        result = matched_plan(self.pools, self.roots, self.anchors, self.control, 1743)
        ids = [i for b in result["batches"] for i in b["roots"]]
        self.assertEqual(len(ids), 384)
        self.assertEqual(set(ids), {r["id"] for r in self.roots if r["split"] == "fit"})
        self.assertTrue(all(len(b["roots"]) == 16 and len(b["anchor_ids"]) == 4
                            and len(b["teacher_control_ids"]) == 16 for b in result["batches"]))
        changed = copy.deepcopy(self.pools)
        changed[ARMS[-1]][0]["target"] = [.25, .5, .25]
        self.assertEqual(matched_plan(changed, self.roots, self.anchors, self.control, 1743), result)

    def test_missing_or_heldout_roots_and_changed_states_are_rejected(self):
        for kind in ("missing", "heldout", "state"):
            pools = copy.deepcopy(self.pools)
            if kind == "missing":
                pools[ARMS[0]].pop()
            elif kind == "heldout":
                pools[ARMS[0]][0]["root"] = 3
            else:
                pools[ARMS[0]][0]["state"]["ply"] = 999
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                matched_plan(pools, self.roots, self.anchors, self.control, 1743)
        self.pools[ARMS[0]][0]["target"] = [float("nan"), 0., 1.]
        with self.assertRaisesRegex(ValueError, "WLD"):
            matched_plan(self.pools, self.roots, self.anchors, self.control, 1743)

    def test_protected_heldout_is_diagnostic_only_and_fit_roots_stay_matched(self):
        heldout = [dict(root=r["id"], target=[0., 1., 0.]) for r in self.roots if r["split"] == "heldout"]
        original = copy.deepcopy(heldout)
        metrics = [dict(root=r["id"], protected_overlap=r["id"] == 3) for r in self.roots]
        clean, excluded = unprotected_holdout(heldout, self.roots, metrics)
        self.assertEqual(excluded, [3])
        self.assertEqual(len(clean), 127)
        self.assertEqual(heldout, original)
        self.assertNotIn(3, [r["root"] for r in clean])
        self.assertTrue(all(r["family"] == self.roots[r["root"]]["family"] for r in clean))
        self.assertEqual(len(matched_plan(self.pools, self.roots, self.anchors, self.control, 1743)["root_order"]), 384)
