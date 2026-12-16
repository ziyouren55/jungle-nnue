import random
import unittest
from unittest.mock import patch

from jungle_nnue.c14_fit import match_slots, ARMS
from jungle_nnue import c14_eval as ev, c14_explore as explore
from jungle_nnue.engine.rules import initial_position, legal_moves


class TestC14(unittest.TestCase):
    def test_match_by_color_and_shortest_trajectory(self):
        groups = {s:[{a:[(s,j,i) for i in range(n+k)] for k,a in enumerate(ARMS[:-1])}
                     for j,n in enumerate([0,3,20])] for s in (-1,1)}
        p = match_slots(groups,random.Random(1),19)
        for a in ARMS[:-1]:
            self.assertEqual(len(set(p[a])),38)
            self.assertEqual([(s,j) for s,j,_ in p[a]],
                             [(s,j) for s in (-1,1) for j in [1]*3+[2]*16])
        with self.assertRaises(ValueError):
            match_slots(groups,random.Random(1),20)

    def test_whole_family_exclusion_and_paired_difference(self):
        rows = []
        for i in range(ev.WIDTH*3):
            a,b = ev.PAIRS[i%ev.WIDTH//2]
            self.assertEqual(ev.sides(i),ev.sides(i^1)[::-1])
            rows.append(dict(family=i//ev.WIDTH,pair=a+'/'+b,overlap=i==2,
                             score=float(a=='8192' and i>=ev.WIDTH)))
        with patch.dict(ev.CFG,families=2),patch.object(ev,'identity','test',create=True):
            result = ev.summarize(rows)
            self.assertEqual(result['accepted'],[1,2])
            self.assertEqual(result['results']['8192/768']['wdl'],[4,0,0])
            self.assertEqual(result['delta']['M1-vs-768']['mean'],1)

    def test_exploration_needs_two_complete_close_scores(self):
        p = initial_position()
        best,alt = [m.to_list() for m in legal_moves(p)[:2]]
        root = dict(move=best,value=0.,completed_depth=4,iterations=[dict(move=alt),dict(move=best)])
        def score(d,v):
            return dict(result=dict(completed_depth=d,value=v))
        for depth,value,probability in [(2,0.,0.),(3,.2,0.),(3,.02,.25)]:
            with patch.object(explore,'decide',side_effect=[score(3,0.),score(depth,value)]):
                move,details = explore.select(p,0,0,root)
                self.assertEqual(details['probability'],probability)
                if probability==0:
                    self.assertEqual(move,best)
        self.assertEqual(explore.select(p,0,24,root),(best,{}))
