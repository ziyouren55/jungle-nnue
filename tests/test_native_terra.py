"""Native layout, geometry, numerical equations and failure boundaries."""
from copy import deepcopy
import ctypes as ct
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from jungle_nnue.engine.context import common_globals, observation
from jungle_nnue.engine.native_terra import NativeEvaluator, SPEC, build, digest, export_model, shapes
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import Position, Rules, initial_position
from jungle_nnue.pikafish_transfer.inference import NUMERICS
from jungle_nnue.pikafish_transfer.relation_evaluator import RelationFastEvaluator
from jungle_nnue.pikafish_transfer.relation_inference import RelationCPU
from jungle_nnue.pikafish_transfer.relations_v3 import extract, table


class NativeTerraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        root = Path(__file__).resolve().parents[1]
        cls.library, _ = build(root, cls.folder/'build')
        weights = {k: [[0.] * shape[1] for _ in range(shape[0])] if len(shape)==2 else [0.] * shape[0]
                   for k, shape in shapes().items()}
        weights['hidden_bias'][0], weights['hidden_bias'][256] = .5, 1.
        weights['fc0.bias'][0], weights['fc0.bias'][30], weights['fc0.bias'][31] = .5, .2, -.1
        weights['fc1.bias'][0] = .7
        weights['fc2.weight'][0][0] = .2
        cls.document = dict(schema=RelationCPU.model_schema, feature_schema=RelationCPU.feature_schema,
                            spec=SPEC, dimensions=3684, classes=['win','loss','draw'], numerics=NUMERICS,
                            encoding=dict(table('terrain').contract), vocabulary_sha256=table('terrain').sha256,
                            provenance={}, weights=weights)
        source = cls.folder/'source.json'
        source.write_text(json.dumps(cls.document))
        cls.source_sha = digest(source.read_bytes())
        cls.artifact = export_model(source, cls.folder/'model', cls.source_sha)
        cls.native = NativeEvaluator(cls.artifact, cls.library, cls.source_sha)
        cls.fast = RelationFastEvaluator(cls.document, {'kind':'relation-v3',**SPEC}, {})

    @classmethod
    def tearDownClass(cls):
        cls.native.close()
        cls.temporary.cleanup()

    def test_mirror_context_river_blocking_and_trap_features(self):
        positions = [initial_position(), Position(initial_position().board,-1,399,199),
                     Position(initial_position().board,1,400,200,Rules(0,0))]
        for blocker in (0,1,-1):
            board = [0]*63
            board[21],board[24],board[22],board[52],board[51] = 7,-2,blocker,-6,3
            positions += [Position(tuple(board),side,100,17) for side in (-1,1)]
        for p in positions:
            trace = self.native.trace(p)
            expected = extract(observation(p,check_terminal=False),SPEC)
            self.assertEqual(trace['views'],[list(v) for v in expected.views])
            self.assertEqual(trace['mirrored'],list(expected.mirrored))
            self.assertEqual(trace['context'],common_globals(p))
            for a,b in zip(self.native.probabilities(p),self.fast.probabilities(p)):
                self.assertAlmostEqual(a,b,places=14)
        trace = self.native.trace(initial_position())
        self.assertEqual(trace['product'][0],.125)
        self.assertEqual(trace['first'][0],.5)
        self.assertAlmostEqual(trace['logits'][0],.3125,places=14)
        self.assertAlmostEqual(trace['logits'][1],-.3,places=14)

    def test_fixed_node_search_preserves_completed_decision(self):
        p = initial_position()
        a = search(p,self.fast,max_nodes=960).to_dict()
        b = search(p,self.native,max_nodes=960).to_dict()
        for key in ('move','pv','completed_depth','nodes','evaluations','stop_reason'):
            self.assertEqual(a[key],b[key])
        self.assertAlmostEqual(a['value'],b['value'],places=12)
        self.assertGreater(self.native.core_seconds(p,10),0)
        with self.assertRaises(ValueError):self.native.core_seconds(p,0)

    def test_bad_identity_truncated_weights_and_manifest_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'model'
            shutil.copytree(self.artifact.parent,target)
            artifact = target/'model.json'
            meta = json.loads(artifact.read_text())
            meta['weight_shapes']['fc0.weight'] = [32,512]
            artifact.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'layout differs'):
                NativeEvaluator(artifact,self.library,self.source_sha)
            shutil.copyfile(self.artifact,artifact)
            with self.assertRaisesRegex(ValueError,'manifest hash differs'):
                NativeEvaluator(artifact,self.library,self.source_sha,'0'*64)
            (target/'weights.f64').write_bytes(b'short')
            with self.assertRaisesRegex(ValueError,'buffer hash or length'):
                NativeEvaluator(artifact,self.library,self.source_sha)

    def test_native_header_rejects_short_message_and_invalid_side(self):
        board = (ct.c_int*63)(*initial_position().board)
        out = (ct.c_double*3)()
        error = ct.create_string_buffer(256)
        for size,side in ((62,1),(63,0)):
            result = self.native.lib.jungle_terra_evaluate(self.native.handle,board,size,side,0,0,400,200,
                                                          out,None,error,len(error))
            self.assertEqual(result,1)
            self.assertIn(b'invalid state header',error.value)
