"""SIMD trial requires exact results and preserves E4a independent parent identity."""
from copy import deepcopy
import unittest
from jungle_nnue.engine_simd_trial import SimdTrial
from jungle_nnue.engine.native_direct_den import ABI as PARENT
from jungle_nnue.engine.native_simd import ABI
class SimdTrialTests(unittest.TestCase):
    def test_identity_and_exact_comparison(self):
        t=SimdTrial();p=dict(models={'M1':dict(source=dict(sha256='s'),artifact=dict(sha256='a'))},unsafe_columns={'M1':[]},library=dict(sha256='c'),baseline_library=dict(sha256='p'),simd=dict(backend='avx2'))
        self.assertEqual(t.expected_identity(p,'M1',False)['search_abi'],PARENT)
        self.assertEqual(t.expected_identity(p,'M1')['search_abi'],ABI)
        self.assertTrue(t.expected_identity(p,'M1')['den_enabled'])
        a=dict(value=.25,completed_depth=1,nodes=2,iterations=[dict(value=.25,nodes=2)],den_stats={'nodes':1})
        t.compare_depth(a,deepcopy(a))
        for key,value in [('value',.25+1e-14),('nodes',3),('den_stats',{'nodes':2})]:
            b={**deepcopy(a),key:value}
            with self.assertRaises(ValueError):t.compare_depth(a,b)
