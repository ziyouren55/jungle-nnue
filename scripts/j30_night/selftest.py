"""Small, isolated tests. Only fixtures are generated, no live results or training."""
import csv
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

import run
from run import plan, schedule, write, fingerprint, sha
from jungle_nnue.c23.logic import opening, outcome, adjudicate, legal_moves, family
from jungle_nnue.c26.cycles import loops


class TestNight(unittest.TestCase):
    def test_config(self):
        self.assertNotEqual(run.OUT,run.OLD)
        self.assertEqual(run.OUT,run.match.OUT)
        self.assertEqual(run.OUT,run.jobs.OUT)
        self.assertEqual(run.ctl.START+run.LIMIT,1797981600)
        self.assertEqual(run.CFG['deadline'],1797983700)
        with self.assertRaises(InterruptedError):
            plan('scale',100)
        self.assertEqual(plan('scale',22000)['total'],5184)
        for mode in ('scale','confirm'):
            budget=plan(mode,22000)
            book={k:[dict(id=str(i),moves=[]) for i in range(n)] for k,n in [('external',256),('main',96)]}
            table=schedule(book,budget)
            keys=[j['key'] for name,args in table.items() for b in run.blocks(name,args,'test') for j in b]
            self.assertEqual(len(keys),budget['total'])
            self.assertEqual(len(set(keys)),len(keys))

    def test_source_records(self):
        records = [dict(seed=2521, moves='abc\\n'), dict(seed=2521, moves='abc\n')]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'source.jsonl'
            run.write_source(path, records)
            self.assertEqual(path.read_bytes().count(b'\n'), 2)
            self.assertEqual(list(run.verify.lines(path)), records)

    def test_repeat(self):
        a=list(range(22))
        self.assertEqual(run.expand(a,32)[16:],a[16:]+a[:10])
        self.assertEqual(run.expand(list(range(16)),32)[16:],list(range(16)))
        with self.assertRaises(ValueError):
            run.expand(a[:9],32)

    def test_pairs(self):
        a=np.array([[[0.,1.],[0.,1.]],[[1.,1.],[1.,1.]]])
        b=np.array([[[0.,.5]],[[.5,.5]]])
        r=run.verify.paired(a,b)
        self.assertEqual(r['score'],[.375,.25,.5])
        self.assertEqual(r['transition']['DW'],6)
        self.assertEqual(r['transition']['LL'],2)
        self.assertEqual(r['seed'],[.375,.375])

    def test_replay(self):
        with tempfile.TemporaryDirectory() as root:
            d=Path(root)
            (d/'matches').mkdir()
            games={}
            book={'external':[],'main':[]}
            for seed in (151000011,151000012,152000011):
                g=opening(seed)
                book['external' if seed<152000000 else 'main'].append(dict(
                    id=str(seed),seed=seed,moves=[m.to_list() for m in g.moves],
                    keys=[family(p) for p in g.positions[9:]]))
                rng=random.Random(seed)
                while not adjudicate(g.position):
                    g.push(rng.choice(legal_moves(g.position)))
                games[str(seed)]=g
            b=dict(mode='confirm',n=2,m=1,total=48)
            table=schedule(book,b)
            write(d/'manifest.json',dict(mode=b['mode']))
            write(d/'budget.json',b)
            write(d/'schedule.json',{k:dict(rows=v[0],nodes=v[1],pairs=v[2]) for k,v in table.items()})
            write(d/'freeze.json',dict(manifest=sha(d/'manifest.json')))
            seal={k:sha(d/k) for k in ('schedule.json','budget.json','freeze.json')}
            write(d/'match-freeze.json',seal)
            for tier,args in table.items():
                with (d/'matches'/(tier+'.jsonl')).open('w') as out, (d/'matches'/(tier+'.csv')).open('w') as f:
                    w=csv.DictWriter(f,fieldnames=['pair','seed','family','side','result'])
                    w.writeheader()
                    for block in run.blocks(tier,args,fingerprint(seal)):
                        for j in block:
                            g=games[j['family']]
                            end=adjudicate(g.position)
                            first,longest=loops(g)
                            x=dict(**j,result=outcome(end.winner,j['side']),end=end.to_dict(),
                                   first=first,longest=longest,
                                   moves=''.join(chr(i+33) for m in g.moves for i in m.to_list()))
                            w.writerow({k:x[k] for k in w.fieldnames})
                            print(json.dumps(x),file=out)
            scores=run.verify.compute(d)
            self.assertEqual(scores['total'],48)
            self.assertFalse(scores['confirm'])
            self.assertTrue('T-U' in run.verify.report(scores))
            write(d/'scores.json',scores)
            self.assertEqual(scores,run.read(d/'scores.json'))
            p=d/'matches/main.jsonl'
            p.write_text(p.read_text().splitlines()[0]+'\n')
            with self.assertRaises(ValueError):
                run.verify.compute(d)


if __name__=='__main__':
    unittest.main()
