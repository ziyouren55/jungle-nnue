"""C14 matched root selection and fixed-step continuation. CPU only."""
import os
import random
import subprocess
import sys
import torch
from .c11_prepare import BASE as C11, PARENT, rows, record, tensors, weight_hash, RelationNetwork
from .c3_training import supervised_rows, batches, losses, verified_export
from .c3_rollouts import bound
from .c14_budget import (ROOT, RUNS, read, require, sha256_file, fingerprint, _family, _write,
                         _binding, Position, replay, Session)
from .engine.native_terra import export_model, NativeEvaluator
from .engine.native_accumulator import column_mask
from .pikafish_transfer.relation_inference import RelationCPU

CFG = read(ROOT/'configs/experiments/rl-c14/fit.json')
BASE = ROOT/CFG['output']
SEED = CFG['seed']
SPEC = dict(mode='terrain',mirror=True,hidden=512)
ARMS = ('768','3072','8192','old')
CP = C11/'training/fit-1730/G8-L/step-000512.pt'


def immutable(path,data):
    if path.exists():
        require(read(path)==data,'changed '+path.name)
    else:
        _write(path,data)


def match_slots(grouped,rng,per_side=2048):
    """Match quotas by opening and color. No score enters the selection."""
    pools = {a:[] for a in ARMS}
    require(set(grouped)=={-1,1},'missing color')
    for slots in grouped.values():
        caps = [min(16,*(len(x) for x in pair.values())) for pair in slots]
        require(sum(caps)>=per_side,'insufficient common supply')
        order = list(range(len(caps)))
        rng.shuffle(order)
        counts = [0]*len(caps)
        while sum(counts)<per_side:
            for i in order:
                if counts[i]<caps[i] and sum(counts)<per_side:
                    counts[i]+=1
        for pair,n in zip(slots,counts):
            for j in range(n):
                u = rng.random()
                for arm,x in pair.items():
                    lo,hi = j*len(x)//n,(j+1)*len(x)//n
                    pools[arm].append(x[lo+int(u*(hi-lo))])
    return pools


def select(lease):
    grouped = {1:[],-1:[]}
    seen = {a:set() for a in ARMS[:-1]}
    for phase,expected in CFG['inputs'].items():
        folder = BASE.parent/phase
        require(sha256_file(folder/'summary.json')==expected,'summary changed')
        stats = read(folder/'summary.json')
        require(stats['identity']==fingerprint(read(folder/'protocol.json')),'protocol changed')
        for k in stats['accepted']:
            if lease.pulse(stage='sample',phase=phase,family=k):
                return
            for side in (-1,1):
                pair = {}
                for arm in ARMS[:-1]:
                    row = next(r for r in stats['games'] if r['k']==k and r['side']==side
                               and r['budget']==int(arm))
                    path = folder/f"game-{row['id']:03}.json"
                    rec = read(path)
                    g = rec['data']
                    require(fingerprint(g)==rec['sha256'] and g['run']==stats['identity'] and
                            g['id']==row['id'] and not row['overlap'],'game binding')
                    states = replay(g['log'])
                    value = g['log']['result']['winner']*side
                    require(row['outcome']==value,'label')
                    choices = []
                    for j in range(16,len(states)-1):
                        state = states[j]
                        if state['side']!=side:
                            continue
                        require(g['turns'][j-16]['actor']=='M1','actor')
                        family = _family(Position.from_dict(state))
                        if family in seen[arm]:
                            continue
                        seen[arm].add(family)
                        choices.append(dict(state=state,id=fingerprint(state),family=family,
                            mc=[int(value==v) for v in (1,-1,0)],offset=j,phase=phase,
                            game=g['id'],source_hash=rec['sha256']))
                    require(len(choices)==row['fresh'],'fresh roots')
                    pair[arm] = choices
                grouped[side].append(pair)
    rng = random.Random(SEED)
    pools = match_slots(grouped,rng)
    old = rows('G8192')
    for source,n in [('C5',3072),('C8',1024)]:
        pools['old'].extend(rng.sample([r for r in old if r['source']==source],n))
    refs = {}
    for arm,pool in pools.items():
        require(len(pool)==len({r['family'] for r in pool})==4096,'dedup')
        path = BASE/(arm+'.json')
        immutable(path,pool)
        refs[arm] = dict(ref=bound(ROOT,path),wld=[sum(r['mc'][i] for r in pool) for i in range(3)],
                         sources=len({r['path'] if arm=='old' else (r['phase'],r['game']) for r in pool}))
    immutable(BASE/'pools.json',refs)
    return refs


def export(folder,model,provenance,x,samples,ds):
    src = folder/'portable.json'
    error = verified_export(src,model,provenance,x,samples[:32])
    ref = bound(ROOT,src)
    artifact = export_model(src,folder/'native',ref['sha256'])
    lib = read(RUNS/'simd-v2/protocol.json')['library']
    engine = NativeEvaluator(artifact,_binding(ROOT,lib),ref['sha256'],sha256_file(artifact))
    cpu = RelationCPU(read(src))
    try:
        unsafe = [i for i,safe in enumerate(column_mask(engine)) if not safe]
        diff = max(abs(a-b) for r in ds[:32] for a,b in zip(
            engine.probabilities(Position.from_dict(r['state'])),cpu.predict(record(r,r['mc']))))
        require(diff<1e-12,'native export')
    finally:
        engine.close()
    return dict(source=ref,artifact=bound(ROOT,artifact),unsafe=unsafe,fp32_error=error,native_error=diff)


def train(lease):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    refs = read(BASE/'pools.json') if (BASE/'pools.json').exists() else select(lease)
    if not refs:
        return
    require(sha256_file(CP)==CFG['checkpoint'],'initial checkpoint')
    state = torch.load(CP,map_location='cpu',weights_only=True)['model']
    m1 = read(RUNS/'simd-v2/protocol.json')['models']['M1']
    initial = read(_binding(ROOT,m1['source']))['provenance']['weights_sha256']
    teacher,_,_ = supervised_rows(ROOT,PARENT)
    cfg = dict(PARENT['training'],steps=256,domain_batch=dict(brainking=3,npz_restart=1))
    anchors = [teacher[i] for i in batches(teacher,cfg,SEED+19,True).flatten().tolist()]
    tx,ty,_ = tensors(anchors,SPEC)
    order = list(range(4096))
    random.Random(SEED+500).shuffle(order)
    immutable(BASE/'sampler.json',dict(indices=order,anchors=[r['id'] for r in anchors]))
    output = {}
    for arm in ARMS:
        if lease.pulse(stage='fit',arm=arm,step=0):
            return
        folder = BASE/arm
        folder.mkdir(exist_ok=True)
        last = folder/'result.json'
        if last.exists():
            output[arm]=read(last)
            continue
        ds = read(_binding(ROOT,refs[arm]['ref']))
        samples = [record(ds[i],ds[i]['mc']) for i in order]
        x,y,_ = tensors(samples,SPEC)
        model = RelationNetwork(SPEC,seed=SEED)
        model.load_state_dict(state)
        require(weight_hash(model)==initial,'M1 start')
        opt = torch.optim.Adam(model.parameters(),lr=5e-5)
        torch.manual_seed(SEED)
        key = fingerprint([lease.identity,arm,refs[arm],sha256_file(BASE/'sampler.json')])
        checkpoint = folder/'checkpoint.pt'
        trace = []
        if checkpoint.exists():
            saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
            require(saved['key']==key,'checkpoint binding')
            model.load_state_dict(saved['model'])
            opt.load_state_dict(saved['optimizer'])
            torch.random.set_rng_state(saved['rng'])
            trace = saved['loss']
        for i in range(len(trace),256):
            a,b = slice(4*i,4*i+4),slice(16*i,16*i+16)
            opt.zero_grad(set_to_none=True)
            loss = (.15*losses(model(*(z[a] for z in tx)),ty[a])[0]+
                    .85*losses(model(*(z[b] for z in x)),y[b])[0])
            require(torch.isfinite(loss).item(),'nonfinite')
            loss.backward()
            opt.step()
            trace.append(loss.item())
            if (i+1)%32==0 or lease.stop.exists():
                temp = folder/'pending.pt'
                torch.save(dict(key=key,model=model.state_dict(),optimizer=opt.state_dict(),
                                rng=torch.random.get_rng_state(),loss=trace),temp)
                os.replace(temp,checkpoint)
                if lease.pulse(stage='fit',arm=arm,step=i+1):
                    return
        provenance = dict(weights_sha256=weight_hash(model),start=initial,step=256,
                          arm=arm,binding=key,seed=SEED)
        output[arm] = export(folder,model,provenance,x,samples,ds)
        immutable(last,output[arm])
    immutable(BASE/'models.json',output)
    lease.pulse(stage='exported')


def main():
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty')
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    binding = dict(revision=revision,config=CFG,python=sys.version,torch=str(torch.__version__))
    with Session(BASE,fingerprint(binding),CFG['seconds']) as lease:
        immutable(BASE/'protocol.json',binding)
        train(lease)


if __name__=='__main__':
    main()
