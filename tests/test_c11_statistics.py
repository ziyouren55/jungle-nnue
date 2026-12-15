import unittest,tempfile
from pathlib import Path
from jungle_nnue.c11_stats import analyze,primary

class TestC11(unittest.TestCase):
    def test_external_pairing_uses_explicit_opponent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scores.csv'
            lines = ['included,opening_seed,color_left,pairing,score_left,wdl']
            for family in (1, 2):
                for colour in ('black', 'white'):
                    lines.append(f'1,{family},{colour},M1/Misty-T100,1,W')
                    lines.append(f'1,{family},{colour},W75/Misty-T100,0.5,D')
            path.write_text(chr(10).join(lines))
            self.assertEqual(analyze(path, draws=100)['paired'], {})
            result = analyze(path, draws=100, opponent='Misty-T100')
            self.assertEqual(result['paired']['W75/M1']['mean'], -.5)
            self.assertEqual(result['paired']['W75/M1']['ci95'], [-.5, -.5])

    def test_pairs(self):
        from jungle_nnue.c11_prepare import schedule
        jobs=schedule()
        core=jobs['old']+jobs['new']+jobs['external']
        allpairs=core+jobs['extension']+jobs['control']
        self.assertEqual(len(set(core))*96,1152)
        self.assertEqual(len(set(allpairs))*96,1824)
        self.assertEqual(allpairs.count(('H0','Misty-D4')),1)

    def test_shared(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'scores.csv'
            rows=['included,opening_seed,color_left,pairing,score_left,wdl']
            for i in range(48):
                for c in ('black','white'):
                    for s in (1729,1730):
                        w=int((i%2)==(s%2))
                        rows.append(f'1,{i},{c},MC-{s}/S-{s},{w},'+('W' if w else 'L'))
                        rows.append(f'1,{i},{c},TD8-{s}/MC-{s},1,W')
            path.write_text('\n'.join(rows))
            t=primary(analyze(path,draws=1000))
            self.assertEqual(t['H1']['joint']['ci975'],[0.,0.])
            self.assertFalse(t['H1']['supported'])
            self.assertTrue(t['H2']['supported'])
            path.write_text('\n'.join(rows+[rows[-1]]))
            with self.assertRaises(AssertionError):analyze(path)
