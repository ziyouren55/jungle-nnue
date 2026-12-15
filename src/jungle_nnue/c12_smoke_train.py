"""C12 smoke only: matched short updates plus a kill/restart equivalence test."""
import hashlib
import json
import os
import random
import signal
import sys
import torch
from .c12_smoke import (BASE, C11, GAMES, CONFIG, CFG, ROOT, PARENT,
                        _binding, _write, read, bound, committed_config)
from .c12_session import Session
from .c11_prepare import rows, record, tensors, weight_hash, RelationNetwork, MODEL_SPEC
from .c3_training import supervised_rows, batches, losses, verified_export
from .c3_rollouts import replay, Position, _family, run_schedule, make_openings, rules_families
from .c4_training import save_checkpoint

SPEC = {**MODEL_SPEC, 'hidden':512}
SEED = CFG['training_seed']


def examples():
    schedule = read(GAMES/'schedule.json')
    refs = read(GAMES/'verified.json')
    assert len(refs) == len(schedule['tasks']) == 8
    assert read(GAMES/'status.json')['state'] == 'completed'
    seen = set()
    pools = {'Control':[], 'RL':[]}
    blocked = set()
    counts = []
    for task in schedule['tasks']:
        game = read(_binding(ROOT, refs[task['id']]))
        assert task == game['assignment']
        log = game['log']
        states = replay(log)
        blocked.update(rules_families(states))
        start = 16 + task['producer']
        name = 'RL' if task['players'][task['producer']] == 'M1' else 'Control'
        choices = []
        for ply in range(start, len(states)-1, 2):
            s = states[ply]
            family = _family(Position.from_dict(s))
            if (name, family) in seen:
                continue
            seen.add((name,family))
            value = log['result']['winner'] * s['side']
            choices.append(dict(state=s, id=[task['id'],ply],
                                mc=[int(value==k) for k in (1,-1,0)]))
        counts.append(len(choices))
        assert len(choices) >= 8, counts
        pools[name].extend(choices[i*len(choices)//8] for i in range(8))
    assert all(len(pool)==32 for pool in pools.values())
    return pools, blocked, counts


def fit(name, pool, steps, teacher, initial, crash=False):
    folder = BASE/'fit'/name
    model = RelationNetwork(SPEC, seed=SEED)
    model.load_state_dict(initial)
    expected = read(C11/'training/1730/MC/checkpoints.json')['weights']['512']
    assert weight_hash(model) == expected
    opt = torch.optim.Adam(model.parameters(), lr=5e-5)
    order = list(range(steps*16))
    random.Random(SEED+500).shuffle(order)
    samples = [record(pool[i],pool[i]['mc']) for i in order]
    x,y,_ = tensors(samples,SPEC)
    indexes = []
    for delta, split in [(19,(3,1)),(71,(12,4))]:
        cfg = {**PARENT['training'], 'steps':steps,
               'domain_batch':dict(brainking=split[0], npz_restart=split[1])}
        indexes.append(batches(teacher,cfg,SEED+delta,True))
    idx = torch.cat(indexes,dim=1) if name=='S' else indexes[0]
    teachers = [teacher[int(k)] for k in idx.flatten()]
    tx,ty,_ = tensors(teachers,SPEC)
    plan = dict(roots=[] if name=='S' else [pool[i]['id'] for i in order],
                teacher=[r['id'] for r in teachers], targets=[] if name=='S' else y.tolist())
    fingerprint = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    identity = dict(start=expected, sampler=fingerprint, steps=steps, lr=5e-5,
                    code=bound(ROOT, ROOT/'src/jungle_nnue/c12_smoke_train.py'),
                    config=bound(ROOT, CONFIG), torch=str(torch.__version__))
    with Session(folder,dict(arm=name, **identity),120) as session:
        _write(folder/'sampling.json',plan)
        torch.manual_seed(SEED)
        checkpoints = sorted(folder.glob('step-*.pt'))
        first = 0
        trace = []
        if checkpoints:
            state = torch.load(checkpoints[-1],map_location='cpu',weights_only=True)
            assert state['binding']==identity
            model.load_state_dict(state['model'],strict=True)
            opt.load_state_dict(state['optimizer'])
            torch.random.set_rng_state(state['torch_rng'])
            first, trace = state['step'],state['curve']
        print(name,'resume at',first,flush=True)
        for i in range(first,steps):
            k = idx.shape[1]
            a = slice(i*k,(i+1)*k)
            b = slice(i*16,(i+1)*16)
            opt.zero_grad(set_to_none=True)
            loss = losses(model(*(v[a] for v in tx)),ty[a])[0]
            if name!='S':
                loss = .15*loss + .85*losses(model(*(v[b] for v in x)),y[b])[0]
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            trace.append(loss.item())
            pause = session.pulse(step=i+1)
            if (i+1)%32==0 or i+1==steps or pause:
                save_checkpoint(folder,model,opt,i+1,identity,trace,[],[],ROOT)
            if pause:
                return None
            if crash and i+1==37:
                print('intentional self SIGKILL at step 37',flush=True)
                os.kill(os.getpid(),signal.SIGKILL)
        h = weight_hash(model)
        path = folder/'portable.json'
        error = verified_export(path,model,dict(weights_sha256=h,**identity),x,samples[:32])
        result = dict(hash=h,portable=bound(ROOT,path),error=error,
                      trace=trace,first=first,sampler=fingerprint)
        _write(folder/'result.json',result)
        print(name,h,error,flush=True)
        return result


def main():
    committed_config(ROOT,CONFIG)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cp = C11/'training/fit-1730/G8-L/step-000512.pt'
    assert bound(ROOT,cp)['sha256']==CFG['checkpoint']
    init = torch.load(cp,map_location='cpu',weights_only=True)['model']
    old = rows('G8192')[:1024]
    teacher = supervised_rows(ROOT,PARENT)[0]
    if sys.argv[1:] == ['crash-test']:
        if (BASE/'fit/restart').exists():
            raise FileExistsError('fault injection is single use')
        fit('restart',old,64,teacher,init,True)
        return
    assert sys.argv[1:]==['verify']
    resumed = fit('restart',old,64,teacher,init)
    baseline = fit('continuous',old,64,teacher,init)
    assert resumed['first'] in (32,64)
    for k in ('hash','sampler','trace'):
        assert resumed[k]==baseline[k], k
    pools,blocked,counts = examples()
    print('unique production states by game', counts,flush=True)
    results = {name:fit(name,data,2,teacher,init) for name,data in
               {**pools,'Old':old[:32],'S':old[:32]}.items()}
    assert len({r['hash'] for r in results.values()})==4
    players = {name:results[name]['portable'] for name in ('RL','Control')}
    opening = make_openings(dict(opening_count=1,opening_seed=73512100,opening_plies=16),blocked)
    tasks = [dict(id='swap-'+str(i),opening=0,nodes=960,players=list(players)[::1-2*i]) for i in (0,1)]
    receipt = run_schedule(ROOT,BASE/'evaluation',tasks,opening['games'],players,
                           {**PARENT,'cpus':CFG['workers'][:2]},300)
    assert len(receipt['games'])==2
    _write(BASE/'evaluation/receipt.json',receipt)
    before = read(BASE/'before-resume.json')
    after = read(GAMES/'verified.json')
    assert len(before)==1 and all(after[k]==v for k,v in before.items())
    _write(BASE/'smoke-result.json',dict(collection=counts,reused=len(before),verified=len(after),
           restart=read(BASE/'fit/restart/status.json'),exact=resumed['hash'],
           sampler=resumed['sampler'],matched_steps=len(resumed['trace']),
           arms=results,evaluation=len(receipt['games']),formal=False))


if __name__=='__main__':
    main()
