"""Keep run-specific worker bindings out of the test interpreter."""
import subprocess
import sys
import unittest


class C26(unittest.TestCase):
    def test_protocol(self):
        subprocess.run([sys.executable,'-B','-c',"""
import runpy
runpy.run_path('scripts/c26.py')
from jungle_nnue.c26 import pipeline as p,review,verify,inputs,cycles
from jungle_nnue.c23.control import CFG,OUT,START
assert OUT.parent.name=='rl-c26' and review.D.parent==OUT and p.jobs.OUT==OUT
assert CFG['deadline']==START+43200 and CFG['lambda']==dict(A=1,B=.5)
assert CFG['external_arms']==['A','B','Mix']
means=dict(external=22,main=5,standard=37)
assert [inputs.timing(t,means,12)['N'] for t in [0,20500,26000,36000]]==[384,256,128,0]
assert inputs.timing(1,{},12)['N']==128
q=[dict(id=str(i),moves=[]) for i in range(16)]
for stage,count in [('main',64),('external',224),('standard',64)]:
    jobs=next(p.schedule({stage:q},stage,'test'))
    assert len(jobs)==len({j['key'] for j in jobs})==count
    assert sum(j['pair']=='H0-Misty' for j in jobs)==(32 if stage=='external' else 0)
    assert all(j['nodes']==CFG[stage+'_nodes'] for j in jobs)
    assert all(j['pair']=='B-A' for j in jobs if stage!='external')
from types import SimpleNamespace as NS
def synthetic(n):
    return NS(positions=[NS(board=i%4,side=(-1)**i) for i in range(17+n)])
assert cycles.loops(synthetic(11))==(None,None)
assert cycles.loops(synthetic(60))[1]==dict(start=16,stop=76,period=4,length=60)
from jungle_nnue.c23.logic import initial_position
assert 'us' in cycles.describe(initial_position(),1)
"""],check=True)
