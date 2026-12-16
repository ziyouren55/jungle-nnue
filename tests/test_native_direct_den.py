"""Independent variable-horizon minimax, all real defenses, FIFO and rollback."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from native_fixture import write_artifact
from jungle_nnue.engine.native_direct_den import NativeDenSearcher,build,validate_stats,line_audit,audit_den_native
from jungle_nnue.engine.native_history import NativeHistorySearcher,build as parent_build
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.rules import Position,Rules,initial_position
from jungle_nnue.engine.verification import independent_moves,independent_outcome,independent_play


def position(pieces,side=1,ply=0,nc=0,rules=Rules()):
    board=[0]*63
    for square,piece in pieces.items():board[square]=piece
    return Position(tuple(board),side,ply,nc,rules)


def oracle(p,depth,extra,evaluator,distance=0):
    end=independent_outcome(p)
    if end:return (10000-distance)*end['winner']*p['side'] if end['winner'] else 0.,set()
    threatened=any(dst==(3 if side>0 else 59) for side in (1,-1)
                   for src,dst in independent_moves({**p,'side':side}))
    if not depth and (not extra or not threatened):return evaluator(Position.from_dict(p)),set()
    values={m:-oracle(independent_play(p,m),max(0,depth-1),extra if depth else extra-1,evaluator,distance+1)[0]
            for m in independent_moves(p)}
    value=max(values.values()); return value,{m for m,v in values.items() if v==value}


class DirectDenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory(); folder=Path(cls.temp.name); root=Path(__file__).resolve().parents[1]
        a,_=parent_build(root,folder/'parent'); b,_=build(root,folder/'candidate'); artifact,sha=write_artifact(folder,safe_inputs=True)
        cls.parent_model=NativeEvaluator(artifact,a,sha); cls.model=NativeEvaluator(artifact,b,sha)
        cls.parent=NativeHistorySearcher(cls.parent_model); cls.on=NativeDenSearcher(cls.model); cls.off=NativeDenSearcher(cls.model,False)

    @classmethod
    def tearDownClass(cls):cls.model.close(); cls.parent_model.close(); cls.temp.cleanup()

    def comparable(self,r):
        r=r.to_dict()
        for key in ('algorithm','native_abi','seconds','den_stats'):r.pop(key,None)
        r['iterations']=[{k:v for k,v in row.items() if k not in ('seconds','cumulative_seconds')} for row in r['iterations']]
        return r

    def test_off_preserves_full_parent_search_and_cache(self):
        for p in (initial_position(),position({0:1,52:-1}),Position(initial_position().board,-1,397,197)):
            for cap in (0,1,16,50000):
                limits=dict(max_nodes=256,tt_capacity=cap)
                self.assertEqual(self.comparable(self.off.search(p,**limits)),self.comparable(self.parent.search(p,**limits)))
        with self.assertRaises(ValueError):NativeDenSearcher(self.model,1)
        with self.assertRaises(ValueError):NativeHistorySearcher(self.model)

    def test_all_legal_defenses_match_independent_minimax_and_small_fifo(self):
        cases=[position({0:1,52:-1}),position({51:2,52:-1,6:-7}),position({2:1,52:-1}),
               position({17:2,62:-8}),position({21:6,24:-2,22:-1}),position({15:-7,43:2},-1)]
        for p in cases:
            for depth in (1,2):
                value,best=oracle(p.to_dict(),depth,2,self.parent_model)
                for cap in (0,3,64):
                    r=self.on.search(p,max_depth=depth,tt_capacity=cap,stop_on_forced_loss=False)
                    self.assertEqual(r.value,value); self.assertIn(tuple(r.move.to_list()),best)
                    self.assertLessEqual(r.max_reached_depth,depth+2)
                    for row in r.iterations:
                        expected,_=oracle(p.to_dict(),row['depth'],2,self.parent_model)
                        self.assertEqual(row['value'],expected)

    def test_direct_proof_counter_den_and_draw_priority(self):
        lost=self.on.search(position({0:1,52:-1}),max_depth=1)
        self.assertEqual((lost.value,lost.stop_reason),(-9998.,'proven_loss'))
        defense=self.on.search(position({51:2,52:-1,6:-7}),max_depth=1)
        self.assertEqual(defense.move.to_list(),[51,52])
        win=self.on.search(position({2:1,52:-1},ply=399,nc=199),max_depth=1)
        self.assertEqual((win.move.to_list(),win.value),([2,3],9999.))
        draw=self.on.search(position({0:1,52:-1},ply=399,nc=199),max_depth=1)
        self.assertEqual(draw.value,0.)
        quiet=self.on.search(initial_position(),max_depth=2)
        self.assertEqual(quiet.extension_nodes,0)

    def test_budget_interruption_and_total_ply_cap_preserve_valid_iterations(self):
        p=position({51:2,52:-1,6:-7}); first=self.on.search(p,max_depth=1)
        partial=self.on.search(p,max_depth=4,max_nodes=first.nodes+1)
        self.assertEqual((partial.completed_depth,partial.value,partial.pv),(1,first.value,first.pv))
        for limits in (dict(max_nodes=1),dict(cancel=lambda:True),dict(time_limit=.001)):
            r=self.on.search(p,**limits); self.assertEqual(r.cache_stats['restored'],1)
            self.assertEqual(r.cache_stats['pushes'],r.cache_stats['pops'])
        deep=position({0:1,62:-1},rules=Rules(max_plies=2,max_no_capture=0))
        r=self.on.search(deep,max_depth=64)
        self.assertEqual(r.completed_depth,64); self.assertLessEqual(r.max_reached_depth,64)
        self.assertEqual(self.comparable(self.on.search(p,max_depth=1)),self.comparable(first))

    def test_reject_statistics_identity_and_pv_allowance_corruption(self):
        p=position({0:1,52:-1}); r=self.on.search(p,max_depth=1).to_dict()
        for key in ('nodes','triggers','checks'):
            bad=deepcopy(r['den_stats']); bad['totals'][key]+=r['nodes']+1
            with self.assertRaises(ValueError):validate_stats(bad,r,True)
        with self.assertRaises(ValueError):line_audit(p.to_dict(),r['iterations'][0],0,None)
        line_audit(p.to_dict(),r['iterations'][0],2,None)
        bad=deepcopy(r); bad['algorithm']='wrong'
        with self.assertRaises(ValueError):audit_den_native(p.to_dict(),dict(result=bad,native_identity=self.on.identity),{},None,self.on.identity,510)
