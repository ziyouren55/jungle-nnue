"""Full-key collisions, tiny-cap FIFO and lazy PV construction in TT saving."""
from pathlib import Path
from tempfile import TemporaryDirectory
import test_native_tt_hash as fixtures
from native_fixture import write_artifact
from jungle_nnue.engine.native_tt_hash import NativeTTHashSearcher, build
from jungle_nnue.engine.native_tt_save import NativeSaveSearcher
from jungle_nnue.engine.native_terra import NativeEvaluator
from jungle_nnue.engine.native_search import NativeRules
from jungle_nnue.engine.rules import initial_position


class SaveTests(fixtures.TTHashTests):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory();folder=Path(cls.temp.name)
        root=Path(__file__).resolve().parents[1]
        a,_=build(root,folder/'parent')
        b,_=build(root,folder/'save',save=True,debug=True)
        c,_=build(root,folder/'collisions',save=True,debug=True,collisions=True,ubsan=True)
        artifact,sha=write_artifact(folder,safe_inputs=True)
        cls.models=[NativeEvaluator(artifact,lib,sha) for lib in (a,b,c)]
        cls.old=NativeTTHashSearcher(cls.models[0]);cls.new=[NativeSaveSearcher(m) for m in cls.models[1:]]

    def test_identity_and_external_rule_layout_are_preserved(self):
        with self.assertRaises(ValueError):NativeSaveSearcher(self.models[0])
        for model in self.models[1:]:
            rules=NativeRules(model.lib._name,expected_abi=self.old.abi)
            self.assertEqual(rules.inspect(initial_position())['position'],initial_position())
