"""Exact SIMD operation ordering, tails, fallback, cache and search equivalence."""
from copy import deepcopy
import ctypes as ct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from native_fixture import write_artifact
from jungle_nnue.engine.native_simd import NativeSimdSearcher,build,audit_simd_native
from jungle_nnue.engine.native_direct_den import NativeDenSearcher,build as scalar_build,audit_den_native
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.rules import initial_position,Position


class SimdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory(); folder=Path(cls.temp.name); cls.root=Path(__file__).resolve().parents[1]
        cls.libs=[scalar_build(cls.root,folder/'scalar')[0],build(cls.root,folder/'simd')[0],
                  build(cls.root,folder/'fallback',force_scalar=True,front=True,block=True)[0],
                  build(cls.root,folder/'both',front=True,block=True)[0]]
        artifact,sha=write_artifact(folder,safe_inputs=True)
        cls.models=[NativeEvaluator(artifact,lib,sha) for lib in cls.libs]
        cls.searchers=[NativeDenSearcher(cls.models[0]),*[NativeSimdSearcher(m) for m in cls.models[1:]]]

    @classmethod
    def tearDownClass(cls):
        for m in cls.models:m.close()
        cls.temp.cleanup()

    def comparable(self,result):
        r=result.to_dict()
        for key in ('algorithm','native_abi','seconds'):r.pop(key,None)
        r['iterations']=[{k:v for k,v in row.items() if k not in ('seconds','cumulative_seconds')} for row in r['iterations']]
        return r

    def test_trace_and_fixed_budget_search_match_scalar_with_fallback(self):
        board=[0]*63;board[51]=2;board[52]=-1;board[6]=-7
        cases=[initial_position(),Position(tuple(board),1,0,0),Position(initial_position().board,-1,397,197)]
        for p in cases:
            expected=self.models[0].trace(p)
            for m in self.models[1:]:self.assertEqual(m.trace(p),expected)
            for limits in (dict(max_depth=2),dict(max_nodes=256,tt_capacity=3)):
                expected=self.comparable(self.searchers[0].search(p,**limits))
                for s in self.searchers[1:]:self.assertEqual(self.comparable(s.search(p,**limits)),expected)
        self.assertEqual(self.searchers[2].identity['simd_backend'],'scalar')

    def test_affine_tails_keep_cancellation_order(self):
        for rows in (1,3,4,5,7,16,21,32,63):
            for cols in (1,7,17,529):
                x=[(-1.)**j*(1.+j%3/8) for j in range(cols)]
                w=[[((i+j)%11-5)/8 for j in range(cols)] for i in range(rows)]
                # Deliberately nonassociative sum; vector lanes must not regroup it.
                if cols>=7:w[0][:7]=[2.**53,1.,-2.**53,3.,-3.,.125,-.125]
                bias=[i/16 for i in range(rows)]; expected=[]
                for i in range(rows):
                    value=0.
                    for j in range(cols):value+=w[i][j]*x[j]
                    expected.append(value+bias[i])
                packed=(ct.c_double*(rows*cols))(*(w[i][j] for j in range(cols) for i in range(rows)))
                for model in self.models[1:]:
                    fn=model.lib.jungle_terra_simd_test_affine
                    ptr=ct.POINTER(ct.c_double); fn.argtypes=[ptr,ptr,ptr,ct.c_int,ct.c_int,ptr];fn.restype=ct.c_int
                    out=(ct.c_double*rows)()
                    self.assertEqual(fn(packed,(ct.c_double*rows)(*bias),(ct.c_double*cols)(*x),rows,cols,out),0)
                    self.assertEqual(list(out),expected)

    def test_new_identity_is_explicit_and_old_audit_rejects(self):
        for model in self.models[1:]:
            with self.assertRaises(ValueError):NativeDenSearcher(model)
        with self.assertRaises(ValueError):NativeSimdSearcher(self.models[0])
        board=[0]*63;board[0]=1;board[52]=-1;p=Position(tuple(board),1,0,0)
        searcher=self.searchers[1];r=searcher.search(p,max_depth=1).to_dict()
        d=dict(result=r,native_identity=searcher.identity,elapsed=r['seconds']+0.01)
        audit_simd_native(p.to_dict(),d,dict(max_depth=1),None,searcher.identity,510)
        with self.assertRaises(ValueError):audit_den_native(p.to_dict(),d,dict(max_depth=1),None,searcher.identity,510)
        for key in ('simd_backend','simd_abi'):
            bad=deepcopy(searcher.identity);bad[key]='wrong'
            with self.assertRaises(ValueError):audit_simd_native(p.to_dict(),{**d,'native_identity':bad},dict(max_depth=1),None,bad,510)
