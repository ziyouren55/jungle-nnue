import copy,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch
import numpy as np
from jungle_nnue.c17_calibration import calibrated,metrics,score_dataset
from jungle_nnue.c16_policy import summarize
from jungle_nnue import c17_coverage as coverage,c15_collect as source
from jungle_nnue.engine.rules import initial_position,legal_moves,Rules
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.profiles import SearchProfile,HASH

class CalibrationTests(unittest.TestCase):
    def test_calibration_preserves_probabilities_and_proper_scoring(self):
        p=np.asarray([[.5,.25,.25]]);q=calibrated(p,1,0,1e-12);np.testing.assert_allclose(q,p)
        labels=np.asarray([[[1,0,0]]*4]);r=metrics(p,labels,1e-12,5)
        self.assertAlmostEqual(r['brier'],.375);self.assertAlmostEqual(r['cross_entropy'],-np.log(.5))
        np.testing.assert_allclose(calibrated(p,2,1,1e-12).sum(1),[1])
    def test_heldout_labels_cannot_select_temperature_or_bias(self):
        cfg=dict(temperatures=[1,2],draw_biases=[0,-2,2],probability_floor=1e-12,bins=5,bootstrap_seed=1)
        p=np.ones((4,3))/3;labels=np.asarray([[[1,0,0]]*8 if i%2==0 else [[0,0,1]]*8 for i in range(4)])
        r=score_dataset({'M1':p},labels,[0,1,2,3],cfg,lambda f:f%2==1)['M1'];self.assertEqual(r['parameters'],dict(temperature=1,draw_bias=-2));self.assertGreater(r['calibrated_minus_raw'],0)
        changed=labels.copy();changed[1]=changed[3]=[1,0,0]
        t=score_dataset({'M1':p},changed,[0,1,2,3],cfg,lambda f:f%2==1)['M1'];self.assertEqual(t['parameters'],r['parameters'])
    def test_multiple_roots_per_family_keep_clustered_pairing(self):
        roots=[];rows=[]
        for i in range(8):
            roots.append(dict(family=i//4,producer_side=1 if i%2==0 else -1,state_sha256=str(i),baseline_outcome=1,baseline_trajectory='same'))
            for j,y in enumerate([1,-1,-1,-1,-1,-1,-1,-1]):rows.append(dict(root=i,replicate=j,outcome=y,trajectory=str(j),protected_overlap=False,interventions=0,probe_calls=0,main_nodes=1,probe_nodes=0,decisions=1))
        r=summarize(rows,roots,dict(roots=8,roots_per_family=4,replicates=8,fit_replicates=4,bootstrap_seed=1));self.assertEqual(r['opening_families'],2);self.assertEqual(r['soft_minus_single'],-1.875)
        with self.assertRaises(ValueError):summarize(rows,roots,dict(roots=8,replicates=8,fit_replicates=4,bootstrap_seed=1))

class CoverageTests(unittest.TestCase):
    def test_four_structural_quantiles_and_global_dedup(self):
        slots=[dict(board_family=str(i),offset=16+2*i) for i in range(12)]
        result=coverage.select_slots(slots,set(),4);self.assertEqual([r['offset'] for r in result],[16,22,30,38]);self.assertEqual([r['relative_slot'] for r in result],[0,1,2,3])
        result=coverage.select_slots(slots,{'0','1'},4);self.assertTrue(all(r['board_family'] not in {'0','1'} for r in result));self.assertIsNone(coverage.select_slots(slots,set(map(str,range(10))),4))
    def test_source_annotation_happens_before_atomic_completion(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);book=root/'book.json';source._write(book,dict(games=[dict(seed=1,log=Game(initial_position(Rules(max_plies=2))).to_dict())]));proto=dict(book=dict(path='book.json',sha256=source.assets.digest(book.read_bytes())))
            runner=Mock();runner.profile=SearchProfile('collect',HASH,nodes=768)
            runner.decide.side_effect=lambda p:dict(main=dict(result=dict(move=legal_moves(p)[0].to_list()),elapsed=0.,native_identity={}))
            with patch.object(source,'ROOT',root),patch.object(source,'BASE',root),patch.object(source,'PROTO',proto),patch.object(source,'BLOCKED',set()),patch.dict(source.RUNNERS,{('M1',768):runner,('H0',768):runner}):
                def fail(data):raise ValueError('annotation failed')
                with self.assertRaisesRegex(ValueError,'annotation failed'):source.play_task((0,1),fail)
                self.assertFalse(source.game_path(0).exists());self.assertTrue((root/'fault-game-0000-attempt-1.json').exists())
                source.play_task((0,2),lambda d:dict(d,unique_M1_root_supply=1));self.assertEqual(source.assets.read(source.game_path(0))['data']['unique_M1_root_supply'],1)
