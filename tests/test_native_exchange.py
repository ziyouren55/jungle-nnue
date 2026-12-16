"""Independent bounded minimax with capture stand-pat, full den replies and rollback."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.native_exchange import NativeExchangeSearcher,build,validate_stats,line_audit
from jungle_nnue.engine.native_direct_den import NativeDenSearcher,build as parent_build
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.rules import Position,Rules,initial_position
from jungle_nnue.engine.verification import independent_moves,independent_outcome,independent_play
from test_native_direct_den import position


def oracle(p,depth,den,captures,total,evaluator,distance=0):
    end=independent_outcome(p)
    if end:return (10000-distance)*end['winner']*p['side'] if end['winner'] else 0.,set()
    ms=independent_moves(p)
    threat=any(dst==(3 if side>0 else 59) for side in (1,-1) for src,dst in independent_moves({**p,'side':side}))
    best=float('-inf');answers=set();kind='ordinary'
    if not depth:
        if threat and den and total:kind='den'
        else:
            best=evaluator(Position.from_dict(p))
            if threat or not captures or not total:return best,set()
            kind='capture';ms=[m for m in ms if p['board'][m[1]]]
    for m in ms:
        value=-oracle(independent_play(p,m),max(0,depth-1),den-(kind=='den'),captures-(kind=='capture'),total-(not depth),evaluator,distance+1)[0]
        if value>best:best=value;answers={m}
        elif value==best:answers.add(m)
    return best,answers


class ExchangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory();folder=Path(cls.temp.name);root=Path(__file__).resolve().parents[1]
        a,_=parent_build(root,folder/'parent');b,_=build(root,folder/'candidate');artifact,sha=write_artifact(folder,safe_inputs=True)
        cls.parent_model=NativeEvaluator(artifact,a,sha);cls.model=NativeEvaluator(artifact,b,sha)
        cls.parent=NativeDenSearcher(cls.parent_model);cls.on=NativeExchangeSearcher(cls.model);cls.off=NativeExchangeSearcher(cls.model,False)

    @classmethod
    def tearDownClass(cls):cls.model.close();cls.parent_model.close();cls.temp.cleanup()

    def comparable(self,r):
        r=r.to_dict()
        for k in ('algorithm','native_abi','seconds','exchange_stats'):r.pop(k,None)
        r['iterations']=[{k:v for k,v in row.items() if k not in ('seconds','cumulative_seconds')} for row in r['iterations']]
        return r

    def test_disabled_is_exact_e4a_with_tt_and_budget(self):
        for p in (initial_position(),position({0:1,52:-1}),position({51:2,52:-1,6:-7})):
            for cap in (0,1,32,50000):
                limits=dict(max_nodes=256,tt_capacity=cap)
                self.assertEqual(self.comparable(self.off.search(p,**limits)),self.comparable(self.parent.search(p,**limits)))
        with self.assertRaises(ValueError):NativeExchangeSearcher(self.model,1)
        with self.assertRaises(ValueError):NativeDenSearcher(self.model)

    def test_exhaustive_capture_and_den_minimax(self):
        cases=[position({0:1,52:-1}),position({51:2,52:-1,6:-7}),position({2:1,52:-1}),
               position({17:2,18:-1,24:-3,62:-8}),position({21:6,24:-2,22:-1}),position({15:-7,43:2},-1)]
        triggers=0
        for p in cases:
            for depth in (1,2):
                value,best=oracle(p.to_dict(),depth,2,2,4,self.parent_model)
                for cap in (0,3,64):
                    r=self.on.search(p,max_depth=depth,tt_capacity=cap)
                    self.assertEqual(r.value,value);self.assertIn(tuple(r.move.to_list()),best)
                    self.assertEqual(r.completed_depth,depth);self.assertEqual(r.stop_reason,'max_depth')
                    self.assertLessEqual(r.max_reached_depth,depth+4)
                    triggers+=r.exchange_stats['totals']['triggers']
        self.assertGreater(triggers,0)

    def test_den_full_replies_terminal_priority_and_no_heuristic_proof_stop(self):
        r=self.on.search(position({0:1,52:-1}),max_depth=2)
        self.assertEqual(r.value,-9998.);self.assertEqual(r.stop_reason,'max_depth');self.assertEqual(r.completed_depth,2)
        r=self.on.search(position({51:2,52:-1,6:-7}),max_depth=1)
        self.assertEqual(r.move.to_list(),[51,52])
        r=self.on.search(position({2:1,52:-1},ply=399,nc=199),max_depth=1)
        self.assertEqual((r.move.to_list(),r.value),([2,3],9999.))
        self.assertEqual(self.on.search(position({0:1,52:-1},ply=399,nc=199),max_depth=1).value,0.)

    def test_budget_cancel_and_path64(self):
        p=position({17:2,18:-1,24:-3,62:-8});first=self.on.search(p,max_depth=1)
        partial=self.on.search(p,max_depth=4,max_nodes=first.nodes+1)
        self.assertEqual((partial.completed_depth,partial.value,partial.pv),(1,first.value,first.pv))
        for limits in (dict(max_nodes=1),dict(cancel=lambda:True),dict(time_limit=.001)):
            r=self.on.search(p,**limits);self.assertEqual(r.cache_stats['restored'],1);self.assertEqual(r.cache_stats['pushes'],r.cache_stats['pops'])
        r=self.on.search(position({0:1,62:-1},rules=Rules(max_plies=2,max_no_capture=0)),max_depth=64)
        self.assertEqual(r.completed_depth,64);self.assertLessEqual(r.max_reached_depth,64)

    def test_reject_stats_and_illegal_extension(self):
        p=position({0:1,52:-1});r=self.on.search(p,max_depth=1).to_dict()
        line_audit(p.to_dict(),r['iterations'][0],True,None)
        for key in ('triggers','checks','extension_nodes'):
            bad=deepcopy(r['exchange_stats']);bad['totals'][key]+=r['nodes']+1
            with self.assertRaises(ValueError):validate_stats(bad,r,True)
        bad=deepcopy(r['iterations'][0]);bad['pv']=[[48,41],[12,13]];bad['move']=[48,41]
        with self.assertRaises(ValueError):line_audit(initial_position().to_dict(),bad,True,None)
