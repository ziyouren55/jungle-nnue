"""Run the isolated configuration without affecting earlier protocols."""
import subprocess
import sys
import unittest


class Joint(unittest.TestCase):
    def test_invariants(self):
        subprocess.run([sys.executable,'-B','-c',"""
import runpy
runpy.run_path('scripts/j28.py')
from jungle_nnue.j28 import pipeline,dispatch,review,verify,learn,fork,common
from jungle_nnue.c23.logic import slots,pool,replay
import budget,streams,json
assert common.OUT==common.jobs.OUT and common.OUT.parent.name=='rl-j28'
q=[dict(id=str(i),moves=[],seed=i) for i in range(256)]
book=dict(optional27external=q[:128],optional27internal=q[:128],external=q,internal=q[:128])
for profile in [None]+budget.decide(0)['profiles']:
    stages=dispatch.timetable(book,profile)
    games=[j for name,args in stages.items() for block in dispatch.blocks(name,args,'test') for j in block]
    assert len(games)==len(set(j['key'] for j in games))==(profile['total'] if profile else 2816)
    if profile:
        assert sum(j['pair']=='H0-Misty' for j in games)==profile['N']*2
        assert stages['main'][0][:profile['high']]==stages['standard'][0]
ledger=common.jobs.get(common.C25/'ledger.gz')
r=next(r for r in ledger if r['accepted'] and r['source']=='self-2521')
x=common.jobs.get(common.C25/'raw/train'/(r['key']+'.json.gz'))
g=replay(x,True)
rs=pool(x)[0]
assert learn.rank(rs)[:16]==slots(rs,'train')[0]
seq=learn.samples(g,learn.rank(rs)[:16],None)
assert [r['id'] for r in seq]==[r['id'] for r in common.jobs.get(common.C25/'self-2521.gz')[:16]]
root=fork.roots(g,x['turns'],x['family'],2521)
assert root['U']>=16 and root['T']>=16
i=root['T']
assert g.moves[i] not in fork.alternatives(g.positions[i],g.moves[i])
z=streams.assign(seq,seq[:3],seq[:5])
assert z[-1]==3 and z[1][:13]==seq[:13]==z[2][:13]
assert verify.boot([1,1])==[1,1,1]
"""],check=True)
