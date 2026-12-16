"""PVS-off equivalence, float/zero bounds, re-search and interrupted rollback."""
from array import array
from copy import deepcopy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.native_history import NativeHistorySearcher,build as build_parent
from jungle_nnue.engine.native_pvs import NativePvsSearcher,audit_pvs_native,build,validate_stats
from jungle_nnue.engine.native_terra import NativeEvaluator,digest
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import Move,Position,adjudicate,initial_position,legal_moves,play


class PvsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory(); cls.folder=Path(cls.temp.name)
        root=Path(__file__).resolve().parents[1]
        parent,_=build_parent(root,cls.folder/'parent'); candidate,_=build(root,cls.folder/'candidate')
        artifact,sha=write_artifact(cls.folder,safe_inputs=True)
        cls.parent_model=NativeEvaluator(artifact,parent,sha); cls.model=NativeEvaluator(artifact,candidate,sha)
        cls.parent=NativeHistorySearcher(cls.parent_model)
        cls.off=NativePvsSearcher(cls.model,False); cls.on=NativePvsSearcher(cls.model)
        zero=cls.folder/'zero'; zero.mkdir(); artifact,sha=write_artifact(zero,safe_inputs=True)
        values=array('d'); values.frombytes((zero/'weights.f64').read_bytes())
        values[-387:]=array('d',[0.])*387; (zero/'weights.f64').write_bytes(values.tobytes())
        meta=json.loads(artifact.read_text()); meta['weights.f64']['sha256']=digest(values.tobytes()); artifact.write_text(json.dumps(meta))
        cls.zero_parent_model=NativeEvaluator(artifact,parent,sha); cls.zero_model=NativeEvaluator(artifact,candidate,sha)
        cls.zero_parent=NativeHistorySearcher(cls.zero_parent_model); cls.zero=NativePvsSearcher(cls.zero_model)

    @classmethod
    def tearDownClass(cls):
        for model in (cls.model,cls.parent_model,cls.zero_model,cls.zero_parent_model): model.close()
        cls.temp.cleanup()

    def comparable(self,result):
        r=result.to_dict()
        for key in ('algorithm','native_abi','seconds','pvs_stats'): r.pop(key,None)
        r['iterations']=[{k:v for k,v in it.items() if k not in ('seconds','cumulative_seconds')} for it in r['iterations']]
        return r

    def test_pvs_off_keeps_history_parent_pv_counts_and_cache(self):
        for p in (initial_position(),Position(initial_position().board,-1),Position(initial_position().board,1,397,197)):
            for cap in (0,1,16,50000):
                limits=dict(max_nodes=256,tt_capacity=cap)
                self.assertEqual(self.comparable(self.off.search(p,**limits)),self.comparable(self.parent.search(p,**limits)))
        with self.assertRaises(ValueError):NativeHistorySearcher(self.model)
        with self.assertRaises(ValueError):NativePvsSearcher(self.parent_model)
        with self.assertRaises(ValueError):NativePvsSearcher(self.model,1)

    def test_float_values_and_research_match_parent_and_independent_python(self):
        p=initial_position(); positions=[p]; rng=random.Random(73771)
        for i in range(40):
            if adjudicate(p) is not None:break
            p=play(p,rng.choice(legal_moves(p)))
            if i in (3,7,15,23,31,39) and adjudicate(p) is None:positions.append(p)
        board=[0]*63; board[14],board[20],board[0]=1,2,-3; positions.append(Position(tuple(board)))
        researches=0; scouts=0
        for p in positions:
            for cap in (0,16):
                limits=dict(max_depth=3,tt_capacity=cap)
                a=self.on.search(p,**limits); b=self.parent.search(p,**limits)
                self.assertEqual(a.value,b.value); self.assertEqual([it['value'] for it in a.iterations],[it['value'] for it in b.iterations])
                state=p
                for move in a.pv:self.assertIn(move,legal_moves(state)); state=play(state,move)
                researches+=a.pvs_stats['researches']; scouts+=a.pvs_stats['scout_calls']
        self.assertGreater(scouts,0); self.assertGreater(researches,0)
        p=positions[-1]; limits=dict(max_depth=3,tt_capacity=0)
        self.assertEqual(self.on.search(p,**limits).value,search(p,self.parent_model,**limits).value)
        a=self.on.search(initial_position(),max_nodes=256)
        self.on.search(Position(initial_position().board,-1),max_nodes=128)
        b=self.on.search(initial_position(),max_nodes=256)
        self.assertEqual(self.comparable(a),self.comparable(b)); self.assertEqual(a.pvs_stats,b.pvs_stats)

    def test_zero_adjacent_window_and_terminal_distance(self):
        p=initial_position(); a=self.zero.search(p,max_depth=3); b=self.zero_parent.search(p,max_depth=3)
        self.assertEqual(a.value,0.); self.assertEqual(a.value,b.value); self.assertGreater(a.pvs_stats['scout_calls'],0)
        board=[0]*63; board[10]=2; board[62]=-1
        result=self.on.search(Position(tuple(board)),max_depth=3)
        self.assertEqual(result.move,Move(10,3)); self.assertEqual(result.value,9999)

    def test_node_time_cancel_and_research_restore_root(self):
        p=initial_position()
        for limits in (dict(max_nodes=1),dict(cancel=lambda:True),dict(time_limit=.001),
                       *[dict(max_depth=4,max_nodes=n,tt_capacity=1) for n in (64,128,256,512,1024)]):
            result=self.on.search(p,**limits)
            self.assertEqual(result.cache_stats['restored'],1)
            self.assertEqual(result.cache_stats['pushes'],result.cache_stats['pops'])
            self.assertEqual(result.pvs_stats['full_window_nodes']+result.pvs_stats['scout_window_nodes'],result.nodes)
        self.assertEqual(self.on.search(p,max_nodes=64).nodes,64)
        self.assertEqual(self.on.search(p,max_depth=3,use_ordering=False).value,
                         self.parent.search(p,max_depth=3,use_ordering=False).value)

    def test_pvs_identity_and_node_accounting_corruption_are_rejected(self):
        r=self.on.search(initial_position(),max_nodes=256).to_dict()
        for changes in (dict(full_window_nodes=r['nodes']+1),dict(enabled=0),dict(research_nodes=r['nodes']+1)):
            with self.assertRaises(ValueError):validate_stats({**r['pvs_stats'],**changes},r,True)
        bad=deepcopy(r); bad['algorithm']='old'
        with self.assertRaisesRegex(ValueError,'identity'):
            audit_pvs_native(None,dict(result=bad,native_identity=self.on.identity),{},None,self.on.identity,510)
