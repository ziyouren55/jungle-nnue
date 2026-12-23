"""Stack review checks using local receipts without new searches or compilation."""
import copy
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'artifacts/runs/rl-j30-stack/20261223-v1/parallel-v1'


@unittest.skipUnless((RUN/'gate.json').is_file(), 'J30 Stack host receipts required')
class HostTests(unittest.TestCase):
    """Use frozen results only. No timing or new games."""
    def test_counters(self):
        from jungle_nnue.j30_stack.native import validate
        from jungle_nnue.j30_int.base import read
        entries = read(RUN/'gate/G1-2521.json.gz')
        for mode in ('LAST','LOCAL'):
            s = next(x['rows'][0] for x in entries if x['mode']==mode)
            original = s['stats']
            validate(original, mode, s['evals'])
            for name in ('requests','copy_bytes','restored','delta_views','leaf_forward','state_copy_bytes'):
                with self.subTest(path=mode, name=name):
                    with self.assertRaises(ValueError):
                        validate(dict(original, **{name:original[name]+1}), mode, s['evals'])
            bad = copy.deepcopy(original)
            bad['by_view'][0]['leaf_refresh'] += 1
            with self.assertRaises(ValueError):
                validate(bad, mode, s['evals'])

    def test_wrong_backend_rejected(self):
        from jungle_nnue.j30_stack.native import bind
        import ctypes
        import json
        meta = json.loads(next((RUN/'build').glob('*/libraries.json')).read_bytes())
        local = ctypes.CDLL(str(ROOT/meta['libs']['LOCAL-speed']['path']))
        with self.assertRaises(ValueError):
            bind(local, 'LAST', False)
        with self.assertRaises(ValueError):
            bind(local, 'LOCAL', True)

    def test_paired_schedule(self):
        from itertools import permutations
        from jungle_nnue.j30_stack.speed import schedule, PATHS, LABELS, REPS
        jobs = schedule()
        self.assertEqual(len(set(j['key'] for j in jobs)), len(jobs))
        for label in LABELS:
            for rep in range(1, REPS+1):
                blocks = [j for j in jobs if (j['label'], j['rep']) == (label, rep)]
                self.assertCountEqual((tuple(x['order']) for x in blocks), permutations(PATHS))
                self.assertCountEqual((i for b in blocks for i in b['indices']), range(144))

