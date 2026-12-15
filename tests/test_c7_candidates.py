"""Candidate-target semantics and consequential promotion comparisons."""
import unittest

import torch

from jungle_nnue.c7_labels import audit_pairs
from jungle_nnue.c7_pipeline import passed_confirmation
from jungle_nnue.c7_training import CandidateData


class CandidateTests(unittest.TestCase):
    def test_pair_mask_excludes_ambiguous_checked_pair_and_two_constants(self):
        def child(value, verified, kind='value'):
            return {'search':{'6144':{'q':value,'kind':kind},'12288':{'q':verified}}}
        pair_rows = audit_pairs([child(.4,.1),child(.1,.2),child(1.,1.,'direct_terminal'),
                                 child(-1.,-1.,'direct_terminal')], .03)
        masks = {(pair['better'],pair['worse']):pair['use'] for pair in pair_rows}
        self.assertFalse(masks[0,1])
        self.assertFalse(masks[2,3])
        self.assertTrue(masks[2,0])

    def test_value_is_mean_within_each_root_then_over_roots(self):
        data = CandidateData.__new__(CandidateData)
        predictions = torch.tensor([[1.,1.,1.,0.],[0.,0.,0.,0.]],requires_grad=True)
        data.predict = lambda _model, _roots: (predictions,torch.tensor(
            [[True,False,False,False],[True,True,True,False]]))
        data.targets = {'6144':torch.tensor([[0.,-1.,-1.,0.],[1.,0.,0.,0.]])}
        term = data.terms(None,torch.arange(2),'6144',.1,False)['value']
        self.assertAlmostEqual(term.item(),2/3)
        term.backward()
        self.assertEqual(predictions.grad[0,1].item(),0.)

    def test_validation_keeps_group_and_phase_metadata_separate_from_model_inputs(self):
        data = CandidateData.__new__(CandidateData)
        data.groups_and_phases = [('g0', 0), ('g1', 1)]
        data.ids = torch.tensor([[0, 1, -1, -1], [2, 3, -1, -1]])
        data.present = data.ids >= 0
        data.order = torch.zeros(2, 4, 4, dtype=torch.bool)
        utility = torch.tensor([[.2, .0, .0, .0], [.4, .0, .0, .0]])
        data.targets = {budget: torch.tensor([[.0, .4, .0, .0], [.4, .0, .0, .0]])
                        for budget in ('768', '6144')}
        data.predict = lambda _model, roots: (utility[roots], data.present[roots])
        result = data.validation(None, .03)['6144']
        self.assertAlmostEqual(result['phase_regret']['0'], .4)
        self.assertAlmostEqual(result['phase_regret']['1'], 0.)
        self.assertEqual(result['top1_within_delta'], .5)

    def test_promotion_requires_supervision_leg_and_external_interval(self):
        direct = {'score_fraction':.58,'opening_bootstrap_95':[.51,.65]}
        report = {'passed':True,'pairings':{'A3/H0':dict(direct),'A3/S-forward':dict(direct)},
                  'comparisons':{'A3-H0':{'difference':.07,'opening_bootstrap_95':[.01,.13]},
                                 'A3-S-forward':{'difference':0.}},
                  'tactics':{'guards':{'A3':True}}}
        self.assertTrue(passed_confirmation(report,'A3'))
        report['comparisons']['A3-S-forward']['difference']=-.01
        self.assertFalse(passed_confirmation(report,'A3'))
        report['comparisons']['A3-S-forward']['difference']=0.
        report['comparisons']['A3-H0']['opening_bootstrap_95']=[0.,.13]
        self.assertFalse(passed_confirmation(report,'A3'))
