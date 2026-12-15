"""Read-only M1 screening probe. Run in the frozen C13 C checkout."""
import json, hashlib, statistics, sys, time, gc
from pathlib import Path
from collections import Counter
from jungle_nnue.c3_rollouts import evaluators
from jungle_nnue.engine import optimized_search as ab
from jungle_nnue.engine.verification import replay
from jungle_nnue.engine.rules import Position
from jungle_nnue.pikafish_transfer import relations_v3 as rel
from jungle_nnue import leaf_transfer_matches as leaf

root = Path.cwd()
base = root/'artifacts/runs/rl-c13/20261215-c'
folder = base/'evaluation/C/round-00-part-0'
read = lambda f: json.loads(f.read_text())
refs = {Path(x['path']).name:x['sha256'] for x in read(folder/'receipt.json')['games']}
ref = read(base/'protocol/roster.json')['M1']
model = evaluators(root, {'M1':ref})[0]['M1']
samples = []
for i in range(12):
    f = folder/f'misty-M1-Misty-T100-o{i:02d}-s{i%2}.json'
    assert hashlib.sha256(f.read_bytes()).hexdigest() == refs[f.name]
    g = read(f)
    states = replay(g['log'])
    choices = [j for j,t in enumerate(g['turns']) if t['player']=='M1']
    j = choices[(0, len(choices)//2, 3*len(choices)//4)[i%3]]
    samples.append((f.name, 16+j, Position.from_dict(states[16+j]), g['turns'][j]['search']))

def run(pos, order, tt, nodes, depth):
    gc.disable()
    try:
        return ab.search(pos, model, use_ordering=order, tt_capacity=50000 if tt else 0,
                         max_nodes=nodes, max_depth=depth).to_dict()
    finally:
        gc.enable()
        gc.collect(0)

run(samples[0][2],True,True,960,64)
summary = []
configs = [(False,False),(True,False),(False,True),(True,True)]
for i,(name,ply,pos,ref_search) in enumerate(samples):
    variants = {}
    for ordering,tt in configs[i%4:]+configs[:i%4]:
        r=run(pos,ordering,tt,2000000,3)
        assert r['completed_depth']==3
        variants[f'hint{int(ordering)}_tt{int(tt)}']={k:r[k] for k in
            ('nodes','evaluations','value','move','tt_hits','beta_cutoffs','seconds')}
    values=[v['value'] for v in variants.values()]
    assert max(values)-min(values) < 1e-12
    summary.append(dict(game=name,ply=ply,variants=variants))
timers = Counter()
def wrap(fn,key):
    def timed(*args,**kw):
        start=time.perf_counter()
        y=fn(*args,**kw)
        timers[key]+=time.perf_counter()-start
        return y
    return timed
for module,name in [(ab,'legal_moves'),(ab,'adjudicate'),(ab,'_play_legal'),
                    (rel,'relationship_edges'),(rel,'board_indices'),(rel,'extract_features'),
                    (leaf,'observation'),(model,'transfer_extract'),(model,'predict')]:
    setattr(module,name,wrap(getattr(module,name),name))
for row,(_,_,pos,expected) in zip(summary,samples):
    timers.clear()
    r=run(pos,True,True,960,64)
    for k in ('move','nodes','evaluations','completed_depth','pv','value'):
        assert r[k]==expected[k], k
    row['timed960']=dict(timers,total=r['seconds'],nodes=r['nodes'],depth=r['completed_depth'])
print(json.dumps(dict(model=ref,python=sys.version,rows=summary)))
