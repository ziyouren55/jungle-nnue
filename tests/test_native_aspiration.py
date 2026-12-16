"""Root-window failure, exact re-search, budget rollback and disabled equivalence."""
from array import array
from copy import deepcopy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.native_history import NativeHistorySearcher,build as build_parent
from jungle_nnue.engine.native_aspiration import NativeAspirationSearcher,audit_aspiration_native,build,validate_stats
from jungle_nnue.engine.native_terra import NativeEvaluator,digest
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import Position,adjudicate,initial_position,legal_moves,play


class AspirationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory(); cls.folder=Path(cls.temp.name)
        root=Path(__file__).resolve().parents[1]
        parent,_=build_parent(root,cls.folder/'parent'); candidate,_=build(root,cls.folder/'candidate')
        artifact,sha=write_artifact(cls.folder,safe_inputs=True)
        cls.parent_model=NativeEvaluator(artifact,parent,sha); cls.model=NativeEvaluator(artifact,candidate,sha)
        cls.parent=NativeHistorySearcher(cls.parent_model)
        cls.off=NativeAspirationSearcher(cls.model,False); cls.on=NativeAspirationSearcher(cls.model)
        zero=cls.folder/'zero'; zero.mkdir(); artifact,sha=write_artifact(zero,safe_inputs=True)
        values=array('d'); values.frombytes((zero/'weights.f64').read_bytes())
        values[-387:]=array('d',[0.])*387; (zero/'weights.f64').write_bytes(values.tobytes())
        meta=json.loads(artifact.read_text()); meta['weights.f64']['sha256']=digest(values.tobytes()); artifact.write_text(json.dumps(meta))
        cls.zero_model=NativeEvaluator(artifact,candidate,sha); cls.zero=NativeAspirationSearcher(cls.zero_model)

    @classmethod
    def tearDownClass(cls):
        for model in (cls.model,cls.parent_model,cls.zero_model):model.close()
        cls.temp.cleanup()

    def comparable(self,result):
        r=result.to_dict()
        for key in ('algorithm','native_abi','seconds','aspiration_stats'):r.pop(key,None)
        r['iterations']=[{k:v for k,v in it.items() if k not in ('seconds','cumulative_seconds')} for it in r['iterations']]
        return r

    def test_off_preserves_parent_pv_counts_cache_and_fifo(self):
        for p in (initial_position(),Position(initial_position().board,-1),Position(initial_position().board,1,397,197)):
            for cap in (0,1,16,50000):
                limits=dict(max_nodes=256,tt_capacity=cap)
                self.assertEqual(self.comparable(self.off.search(p,**limits)),self.comparable(self.parent.search(p,**limits)))
        with self.assertRaises(ValueError):NativeHistorySearcher(self.model)
        with self.assertRaises(ValueError):NativeAspirationSearcher(self.parent_model)
        with self.assertRaises(ValueError):NativeAspirationSearcher(self.model,1)

    def test_failures_research_match_exact_parent_and_independent_python(self):
        p=initial_position(); positions=[p]; rng=random.Random(73781)
        for i in range(24):
            if adjudicate(p) is not None:break
            p=play(p,rng.choice(legal_moves(p)))
            if i in (3,7,15,23) and adjudicate(p) is None:positions.append(p)
        board=[0]*63; board[14],board[20],board[0]=1,2,-3; small=Position(tuple(board)); positions.append(small)
        highs=lows=0
        for p in positions:
            for cap in (0,16):
                limits=dict(max_depth=3,tt_capacity=cap)
                a=self.on.search(p,**limits); b=self.parent.search(p,**limits)
                self.assertEqual([it['value'] for it in a.iterations],[it['value'] for it in b.iterations])
                self.assertEqual(a.value,b.value); state=p
                for move in a.pv:self.assertIn(move,legal_moves(state)); state=play(state,move)
                highs+=a.aspiration_stats['fail_highs']; lows+=a.aspiration_stats['fail_lows']
        self.assertGreater(highs,0); self.assertGreater(lows,0)
        self.assertEqual(self.on.search(small,max_depth=3,tt_capacity=0).value,
                         search(small,self.parent_model,max_depth=3,tt_capacity=0).value)

    def test_zero_ties_and_mate_force_bounded_full_window_fallback(self):
        self.assertEqual(self.zero.search(initial_position(),max_depth=3).value,0.)
        board=[0]*63; board[17]=2; board[62]=-1; p=Position(tuple(board))
        a=self.on.search(p,max_depth=3); b=self.parent.search(p,max_depth=3)
        self.assertEqual(a.value,9997.); self.assertEqual(a.value,b.value)
        self.assertGreater(a.aspiration_stats['fallbacks'],0)
        self.assertLessEqual(a.aspiration_stats['root_calls'],5*len(a.iterations))

    def test_interrupted_research_restores_root_and_next_call(self):
        p=initial_position(); interrupted=False
        for limits in (dict(max_nodes=1),dict(cancel=lambda:True),dict(time_limit=.001),
                       *[dict(max_depth=4,max_nodes=n,tt_capacity=1) for n in (64,128,256,512,1024)]):
            result=self.on.search(p,**limits)
            self.assertEqual(result.cache_stats['restored'],1)
            self.assertEqual(result.cache_stats['pushes'],result.cache_stats['pops'])
            interrupted|=bool(result.aspiration_stats['researches'] and result.stop_reason!='max_depth')
        self.assertTrue(interrupted)
        a=self.on.search(p,max_nodes=256); self.on.search(Position(p.board,-1),max_nodes=128); b=self.on.search(p,max_nodes=256)
        self.assertEqual(self.comparable(a),self.comparable(b)); self.assertEqual(a.aspiration_stats,b.aspiration_stats)
        self.assertEqual(self.on.search(p,max_depth=3,use_ordering=False).value,self.parent.search(p,max_depth=3,use_ordering=False).value)

    def test_identity_and_research_accounting_corruption_rejected(self):
        r=self.on.search(initial_position(),max_depth=3).to_dict()
        for changes in (dict(full_window_nodes=r['nodes']+1),dict(enabled=0),dict(researches=0),dict(research_nodes=r['nodes']+1)):
            with self.assertRaises(ValueError):validate_stats({**r['aspiration_stats'],**changes},r,True)
        bad=deepcopy(r); bad['algorithm']='old'
        with self.assertRaisesRegex(ValueError,'identity'):
            audit_aspiration_native(None,dict(result=bad,native_identity=self.on.identity),{},None,self.on.identity,510)
