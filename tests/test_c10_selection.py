import unittest
from jungle_nnue.c10_suite import choices,refs,verdict,recipe

class Selection(unittest.TestCase):
    def test_mc_only(self):
        a={'pairings':{n+'/'+m:{'score_fraction':.4} for n in ('Low-MC','W-MC') for m in ('H0',*refs(n))}}
        key='G8-L-512'
        b={'players':['H0',key,'S-L-512'],'tactics':{'guards':{key:True}},
            'comparisons':{key+'-H0':{'difference':0},key+'-S-L-512':{'difference':.1}}}
        from unittest.mock import patch
        with patch('jungle_nnue.c10_suite.read',return_value={'guards':{'Low-MC':True,'W-MC':True}}):
            self.assertEqual(choices(a,b),([key],[]))
            b['tactics']['guards'][key]=False
            self.assertEqual(choices(a,b),([],[]))

    def test_matching(self):
        self.assertEqual(refs('T16-L-512'),['S-L-512','G8-L-512'])
        self.assertEqual(recipe('T8-L'),('G8192',8,.25))
        self.assertEqual(refs('Low-MC'),['Low-S'])
        self.assertEqual(refs('Narrow-L-128'),['S-L-128'])

    def test_guard(self):
        key='G2-L-512'
        r={'passed':True,'tactics':{'guards':{key:True}},
           'pairings':{key+'/'+m:{'score_fraction':.61,'opening_bootstrap_95':[.51,.71]} for m in ('H0','S-L-512')},
           'comparisons':{key+'-'+m:{'difference':.06,'opening_bootstrap_95':[-.04,.13]} for m in ('H0','S-L-512')}}
        self.assertTrue(verdict(r,key)['passed'])
        r['comparisons'][key+'-H0']['opening_bootstrap_95'][0]=-.05
        self.assertFalse(verdict(r,key)['passed'])
