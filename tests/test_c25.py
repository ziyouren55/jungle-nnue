"""C25 must run in a separate interpreter to bind isolated worker paths."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class Protocol(unittest.TestCase):
    def test_stages(self):
        subprocess.run([sys.executable,'-B','-c',"""
import runpy
runpy.run_path('scripts/c25.py')
from jungle_nnue.c24 import match,score
from jungle_nnue.c25 import review,pipeline,verify
from jungle_nnue.c23.control import CFG,OUT
assert OUT.parent.name=='rl-c25' and review.DEST.parent==OUT and match.jobs.OUT==OUT
q=[dict(id=str(i),moves=[]) for i in range(16)]
for stage,count in [('main',384),('external',288),('standard',384)]:
    b=next(match.schedule({stage:q},stage,'demo'))
    assert len(b)==len({j['key'] for j in b})==count
    ext=stage=='external'
    rows=[dict(x,result='D') for x in b]
    r=score.analyze(rows,[x['id'] for x in q],dict(CFG,bootstrap_count=100),ext)
    assert all(x['rate']==.5 for x in r['scores'].values())
    assert all(x['delta']==0 for x in r['diffs'].values())
    for bad in [rows[1:],rows+[rows[0]]]:
        try:
            score.analyze(bad,[x['id'] for x in q],dict(CFG,bootstrap_count=100),ext)
        except (KeyError,ValueError):
            continue
        raise AssertionError('incomplete accepted')
"""],check=True)
