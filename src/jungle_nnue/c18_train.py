"""C18 expected-score training on frozen, audited C15 decisions."""
from collections import Counter
import subprocess
import sys
import numpy as np
from . import c15_collect as old
from . import c17_eval as ev
from .c17_short_train import immutable
from .c12_session import Session
from .engine.search import MATE

ROOT, read, checked, ref = old.ROOT, ev.read, old.checked, old.reference
BASE = ROOT/'artifacts/runs/rl-c18/v1'
FIT = BASE/'fit'
MATCH = BASE/'internal'
ARMS = {'blend': .5, 'search': 1., 'terminal': 0.}
PAIRS = [['blend','terminal'],['blend','M1'],['search','M1'],['blend','search']]
STEPS, SIZE, SEED = 512, 16, 1744
PREV = ev.BASE
SUMMARY = ROOT/'docs/experiments/rl-c15/summary.json'
HOLD = PREV.parent/'short-train-preparation-v1/heldout-unprotected.json'
require = ev.require


def score(v):
    if MATE/2 < abs(v) <= MATE:
        return float(v > 0)
    require(-1 <= v <= 1, 'invalid search score')
    return (1+v)/2


def objective(p, q, z, lam):
    return ((p[:,0]+.5*p[:,2])-(lam*q+(1-lam)*z)).abs().pow(2.5).mean()


def extract(item):
    packet = read(checked(item))
    d = packet['data']
    require(old.digest(d)==packet['sha256'] and d['complete'] and not d['overlap'], 'C15 history')
    if not d['condition'].startswith('8192-'):
        return []
    states = old.replay(d['log'])
    require(len(states)==len(d['turns'])+17, 'opening')
    result = d['producer_side']*d['log']['result']['winner']
    rows = []
    for j,t in enumerate(d['turns'],16):
        if t['actor']!='M1':
            continue
        state, r = states[j], t['result']
        require(t['profile']['nodes']==8192 and t['profile']['backend']==ev.HASH and
                state['side']==d['producer_side'] and r['completed_depth']>0 and
                r['move']==d['log']['moves'][j]['move'], 'C15 decision')
        rows.append(dict(state=state,game=d['id'],condition=d['condition'],ply=j,
                         family=old.family(old.Position.from_dict(state)),
                         q=score(r['value']),z=(result+1)/2))
    return rows


def dataset():
    evidence = read(SUMMARY)['evidence']
    records = read(checked(next(x for x in evidence if x['path'].endswith('/records.json'))))
    records = [r for r in records if old.Path(r["path"]).name.startswith("game-")]
    require(len(records)==320, 'source count')
    with ev.workers('history') as pool:
        groups = [g for g in pool.map(extract,records) if g]
    require(len(groups)==128,'deep games')
    rng = np.random.default_rng(SEED)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(g)
    unique = {}
    for j in range(max(map(len,groups))):
        for g in groups:
            if len(g)>j:
                unique.setdefault(g[j]['family'],g[j])
    rows = list(unique.values())
    require(len(rows)>=2000, 'coverage')
    order = []
    while len(order)<SIZE*STEPS:
        order.extend(rng.permutation(len(rows)).tolist())
    hist = dict(roots=len(rows),games=len(set(r['game'] for r in rows)),
                conditions=dict(Counter(r['condition'] for r in rows)),
                outcomes=dict(Counter(str(r['z']) for r in rows)))
    print(hist,flush=True)
    return dict(rows=rows,order=order[:SIZE*STEPS],stats=hist)


def train(smoke):
    import torch
    from . import c17_fit as f
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = BASE/'smoke' if smoke else FIT
    binding = protocol()
    binding.update(smoke=smoke,torch=str(torch.__version__),library=ev.assets.frozen_binding(ROOT,ev.HASH,'M1')['library'])
    with Session(folder,old.digest(binding),1200) as lease:
        immutable(folder/'protocol.json',binding)
        cache = BASE/'pool.json'
        if not cache.exists():
            immutable(cache,dataset())
        immutable(BASE/'pool-ref.json',ref(cache))
        pool = read(cache)
        hold = read(HOLD)
        require(len(hold)==127 and not ({old.family(old.Position.from_dict(r['state'])) for r in hold}
                & {r['family'] for r in pool['rows']}), 'holdout leakage')
        rows = pool['rows']
        samples = [f.record(r,f.onehot(int(2*r['z']-1)).tolist()) for r in rows]
        data = f.tensors(samples,f.CFG['spec'])
        q,z = (torch.tensor([r[k] for r in rows]) for k in ('q','z'))
        f.CFG.update(seed=SEED,steps=STEPS)
        outputs = {}
        for name,lam in ARMS.items():
            dest = folder/name
            dest.mkdir(exist_ok=True)
            key = old.digest([lease.identity,ref(cache),name])
            model,opt = f.start()
            cp = dest/'checkpoint.pt'
            trace = f.restore(cp,key,model,opt)
            def step(i):
                ids = pool['order'][SIZE*i:SIZE*(i+1)]
                opt.zero_grad(set_to_none=True)
                prob = model(*(x[ids] for x in data[0])).softmax(1)
                loss = objective(prob,q[ids],z[ids],lam)
                require(torch.isfinite(loss),'loss')
                loss.backward()
                require(all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None),'gradient')
                opt.step()
                return loss.item()
            for i in range(len(trace),2 if smoke else STEPS):
                trace.append(step(i))
                if (i+1)%32==0 or lease.stop.exists() or smoke:
                    require(all(torch.isfinite(x).all() for x in model.parameters()),'weights')
                    f.save(cp,key,model,opt,trace)
                    if lease.pulse(stage='fit',arm=name,step=i+1):
                        return
                    if smoke and i==0:
                        expected = step(1),f.weight_hash(model)
                        model,opt = f.start()
                        trace = f.restore(cp,key,model,opt)
                        require((step(1),f.weight_hash(model))==expected,'resume mismatch')
                        trace = f.restore(cp,key,model,opt)
            item = f.export(dest,name,key,model,data,samples,hold,trace,binding['library'])
            immutable(dest/'result.json',item)
            outputs[name] = item
            print(name,len(trace),item['metrics']['brier'],flush=True)
        immutable(folder/'models.json',outputs)


def protocol():
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty repo')
    for k in ('checkpoint','start_model'):
        checked(ev.CFG[k])
    require(ref(HOLD)['sha256']=='148feb0753acadd4fca432b0c2eccf6348c42dc5231e1c6d6538cd80c9591fe4','holdout')
    return dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                sources=old.sources(),config=ref(ev.CFG_PATH),source=ref(SUMMARY),holdout=ref(HOLD),
                seed=SEED,arms=ARMS,steps=STEPS,pairs=PAIRS,python=sys.version)

if __name__=='__main__':
    require(sys.argv[1:] in (['smoke'],['fit']),'action')
    train(sys.argv[1]=='smoke')
