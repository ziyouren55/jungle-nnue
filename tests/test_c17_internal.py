"""C17 paired screening contracts. No native calls or optimizer updates."""
import unittest
from unittest.mock import patch
from jungle_nnue import c17_eval as ev


class ScreenTests(unittest.TestCase):
    def test_seat_pairing(self):
        for k in range(48):
            for j,pair in enumerate(ev.PAIRS):
                i = ev.WIDTH*k+2*j
                self.assertEqual(set(ev.seats(i)),set(pair))
                self.assertEqual(ev.seats(i),ev.seats(i+1)[::-1])

    def test_reject_whole_family_and_pair_scores(self):
        rows = [dict(id=i,overlap=i==5,outcome=0 if i<12 else (1 if i%2 else -1),turns=1)
                for i in range(33*ev.WIDTH)]
        with patch.object(ev,'read',return_value=list(range(1,33))), patch.object(ev,'ID','run',create=True):
            result = ev.summarize(rows)
            self.assertEqual(result['valid'],384)
            self.assertEqual(result['comparisons'][0]['wdl'],[32,0,32])
            self.assertEqual(result['comparisons'][0]['ci95'],[.5,.5])
            with self.assertRaises(ValueError):
                ev.summarize(rows[:-1])
            rows[5]['overlap'] = False
            with self.assertRaises(ValueError):
                ev.summarize(rows)

    def test_history_cutoff(self):
        with patch.object(ev,'family',side_effect=lambda p:p), patch.object(ev,'BLOCKED',{8},create=True), \
                patch.object(ev.Position,'from_dict',side_effect=lambda p:p):
            self.assertFalse(ev.collision(list(range(12))))
            self.assertTrue(ev.collision(list(range(12))+[8]))
