import copy,json,os,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from jungle_nnue import c16_rollouts as batch
from jungle_nnue.c16_policy import select,prefix,target_metrics,summarize
from jungle_nnue.engine.rules import initial_position,legal_moves
from jungle_nnue.engine.game import Game,position_hash
from jungle_nnue.engine.profiles import digest

class C16Tests(unittest.TestCase):
    def test_same_depth_policy_and_incomplete_candidate_rejection(self):
        p=initial_position();best,alt=[m.to_list() for m in legal_moves(p)[:2]];r=dict(move=best,value=0.,completed_depth=3,iterations=[dict(move=alt),dict(move=best)])
        seen=[]
        def probe(child,limits,index):
            seen.append((child.side,limits));return dict(result=dict(completed_depth=2,value=.02*index))
        _,info=select(p,r,0,0,probe,batch.CFG);self.assertEqual(info['probability'],.25);self.assertEqual(seen,[(-p.side,dict(max_depth=2,max_nodes=8192))]*2)
        def incomplete(child,limits,index):return dict(result=dict(completed_depth=0 if index else 2,value=None if index else 0.))
        move,info=select(p,r,0,0,incomplete,batch.CFG);self.assertEqual(move,best);self.assertEqual(info['probability'],0.)
        self.assertEqual(info['rejected'],'zero_complete_probe');self.assertIsNone(info['probes'][-1]['result']['value'])
        self.assertEqual(select(p,r,0,24,probe,batch.CFG),(best,{}))
    def test_prefix_keeps_white_m1_prior_opponent_move_and_counters(self):
        g=Game(initial_position());g.push(legal_moves(g.position)[0]);root=g.position;g.push(legal_moves(g.position)[0]);anchor=dict(position=root.to_dict(),state_sha256=position_hash(root))
        h,off=prefix(g.to_dict(),[dict(actor='H0'),dict(actor='M1')],anchor,opening_plies=0)
        self.assertEqual(off,1);self.assertEqual(Game.replay(h).position,root);self.assertEqual(len(h['moves']),1)
        bad=copy.deepcopy(anchor);bad['position']['ply']+=1
        with self.assertRaises(ValueError):prefix(g.to_dict(),[dict(actor='H0'),dict(actor='M1')],bad,opening_plies=0)
    def test_disjoint_replicates_and_family_brier_comparison(self):
        labels=[1,-1,-1,-1,-1,-1,-1,-1];m=target_metrics(labels,1,4)
        self.assertEqual(m['fit_mean'],[.25,.75,0]);self.assertEqual(m['heldout_mean'],[0,1,0]);self.assertEqual(m['soft_brier'],.125);self.assertEqual(m['single_brier'],2.)
        cfg=copy.deepcopy(batch.CFG);cfg['roots']=4;roots=[];rows=[]
        for i in range(4):
            roots.append(dict(family=i//2,producer_side=1 if i%2==0 else -1,state_sha256=str(i),baseline_outcome=1,baseline_trajectory='baseline'))
            for rep,y in enumerate(labels):rows.append(dict(root=i,replicate=rep,outcome=y,trajectory=str(rep),protected_overlap=False,interventions=1,probe_calls=2,main_nodes=100,probe_nodes=20,decisions=10))
        result=summarize(rows,roots,cfg);self.assertEqual(result['soft_minus_single'],-1.875);self.assertEqual(result['soft_minus_single_ci95'],[-1.875,-1.875])
        with self.assertRaises(ValueError):summarize(rows[:-1],roots,cfg)
    def test_deterministic_duplicates_offer_no_estimator_gain(self):
        m=target_metrics([0]*8,0,4);self.assertEqual(m['soft_brier'],0.);self.assertEqual(m['single_brier'],0.);self.assertTrue(m['unanimous']);self.assertEqual(m['entropy_bits'],0.)
    def test_resume_skips_only_complete_bound_cases(self):
        with TemporaryDirectory() as folder,patch.object(batch,'BASE',Path(folder)),patch.object(batch,'PROTO',{'test':'binding'}),patch.object(batch,'ROOTS',[{}]):
            d=dict(id=0,root=0,replicate=0,run=digest(batch.PROTO),complete=True);batch._write(batch.case_path(0),dict(data=d,sha256=digest(d)));original=batch.case_path(0).read_bytes()
            batch._write(Path(folder)/'paused-case-0001-attempt-1.json',dict(complete=False));self.assertEqual(batch.missing(),list(range(1,8)));self.assertEqual(original,batch.case_path(0).read_bytes())
            d['replicate']=3;batch._write(batch.case_path(0),dict(data=d,sha256=digest(d)))
            with self.assertRaises(ValueError):batch.missing()
    @unittest.skipUnless(os.getenv('CHECK_C16')=='1','requires installed C15 source controls')
    def test_real_source_control_prefix_and_first_primary_search(self):
        from jungle_nnue import playground_simd as assets
        from jungle_nnue.engine.profiles import HASH
        from jungle_nnue.engine.benchmark import signature
        from jungle_nnue.engine.verification import replay
        from jungle_nnue.engine_modes import frozen_runner
        anchors=assets.read(batch.SOURCE/'anchors.json');base=sorted((a for a in anchors if a['condition']=='3072-3072'),key=lambda a:a['id'])
        for a in base[:2]:
            d=assets.read(batch.SOURCE/f"game-{a['id']:04}.json")['data'];h,off=prefix(d['log'],d['turns'],a);self.assertEqual(replay(h)[-1],a['position'])
            with frozen_runner(batch.ROOT,batch.PROFILE,'M1') as (_,choose):
                result=choose(Game.replay(h).position)['main']['result'];self.assertEqual(signature(result),signature(d['turns'][off-16]['result']))
