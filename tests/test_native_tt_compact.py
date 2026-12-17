"""Reuse full-state collision/rollback cases against the exact compact key."""
from pathlib import Path
from tempfile import TemporaryDirectory
import test_native_tt_hash as fixtures
from native_fixture import write_artifact
from jungle_nnue.engine.native_tt_hash import NativeTTHashSearcher, build
from jungle_nnue.engine.native_tt_compact import NativeCompactSearcher
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.native_search import NativeRules
from jungle_nnue.engine.rules import initial_position


class CompactKeyTests(fixtures.TTHashTests):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory();folder=Path(cls.temp.name)
        root=Path(__file__).resolve().parents[1]
        a,_=build(root,folder/'parent')
        b,_=build(root,folder/'compact',compact=True,debug=True)
        c,_=build(root,folder/'collisions',compact=True,debug=True,collisions=True,ubsan=True)
        artifact,sha=write_artifact(folder,safe_inputs=True)
        cls.models=[NativeEvaluator(artifact,lib,sha) for lib in (a,b,c)]
        cls.old=NativeTTHashSearcher(cls.models[0])
        cls.new=[NativeCompactSearcher(m) for m in cls.models[1:]]

    def test_identity_and_external_rule_layout_are_preserved(self):
        with self.assertRaises(ValueError):NativeCompactSearcher(self.models[0])
        for model,searcher in zip(self.models[1:],self.new):
            self.assertEqual(searcher.key_bytes,96)
            rules=NativeRules(model.lib._name,expected_abi=self.old.abi)
            self.assertEqual(rules.inspect(initial_position())['position'],initial_position())
