"""Focused C6 checks for frozen labels and paired admission."""
import unittest

from jungle_nnue.c6_labels import root_id, segmented, summary
from jungle_nnue.c6_pipeline import screen_candidates
from jungle_nnue.c6_training import q_columns


class C6TargetTests(unittest.TestCase):
    def test_four_ordered_bins_and_stable_root_ids(self):
        roots=[{'game_id':'g07','position':{'ply':i}} for i in range(10)]
        rows=segmented(roots,4,'1729:g07')
        self.assertEqual(rows,segmented(list(reversed(roots)),4,'1729:g07'))
        self.assertEqual(len({root_id(r) for r in rows}),4)
        for k, row in enumerate(rows):
            self.assertIn(row['position']['ply'],range(k*10//4,(k+1)*10//4))

    def test_utility_columns_require_same_signed_root_and_outcome(self):
        r={'game_id':'g07','position':{'ply':21,'side':-1},'target_wld':[0,1,0],'board_family':'a'}
        label={'z':[0,1,0],'state':r['position'],'family':'a',
               'search':{'768':{'q':.25},'6144':{'q':-.75}}}
        values=q_columns([r],{'g07:21':label})
        self.assertEqual(values['6144'].item(),-.75)
        with self.assertRaisesRegex(ValueError,'does not match frozen row'):
            q_columns([r],{'g07:21':{**label,'z':[1,0,0]}})

    def test_summary_counts_only_nonzero_sign_crossings(self):
        def p(q):
            return {'q':q,'move':[1,2],'depth':2,'nodes':700,'seconds':.1,'kind':'value','pv_error':0}
        r={'split':'train','game_id':'g','z':[1,0,0],'search':{'768':p(.5),'6144':p(-.5)}}
        self.assertEqual(summary([r])['train']['nonzero_sign_flip'],1)
        self.assertEqual(summary([r])['train']['best_move_changed'],0)

    def test_requires_supervision_and_tactics_for_admission(self):
        scores={'comparisons':{'T2-H0':{'difference':.2},'T2-S-80-C6':{'difference':-.01},
                               'T4-H0':{'difference':.13},'T4-S-80-C6':{'difference':.06},
                               'T5-H0':{'difference':.06},'T5-S-80-C6':{'difference':0}},
                'tactical_guards':{'T2':{'passed':True},'T4':{'passed':False},'T5':{'passed':True}}}
        self.assertEqual(screen_candidates(scores,('T2','T4','T5')),['T5'])
