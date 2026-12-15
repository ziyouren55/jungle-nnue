"""Matched new-experience sampling and fixed-step C12 updates."""
import hashlib
import json
import random
import time
from collections import Counter,defaultdict
import torch
from .c12_pipeline import (ROOT, BASE, C11, PARENT, PREV, C6, CFG, CONFIG, P, D, EV, T, CP,
                           DEADLINE, STOP, RL, CONTROL, OLDARM, S, batch, openings, previous,
                           evaluation, progress, guard, read, bound, _binding, _write, immutable,
                           _family, Position, replay, digest, write_rows, read_jsonl, rows, tactics)
from .c11_prepare import record,tensors,weight_hash,RelationNetwork,MODEL_SPEC
from .c3_training import supervised_rows, batches, losses, verified_export, starting_weights
from .c4_training import save_checkpoint,scores

SPEC={**MODEL_SPEC,'hidden':512}
SEED=CFG['training']


def production(players,pilot):
    opens=openings('P3',256)
    tasks=[]
    for i in range(256):
        opp=('H0','H128','H0','Pure512')[i%4]
        for color in (0,1):
            for source in ('H0','M1'):
                names=[opp,opp]
                names[color]=source
                tasks.append(dict(id=f'{source}-{i:03d}-{color}',opening=i,players=names,
                                  producer=color,opponent=opp,nodes=768))
    items=batch('P3','pilot',tasks[:64],opens,players)
    if not pilot:
        items+=batch('P3','main',tasks[64:],opens,players)
    blocked=previous('P3')
    seen=[set(),set()]
    slots=defaultdict(list)
    diagnostics=[]
    for j in range(0,len(items),2):
        guard()
        pair=[]
        moves=[]
        for a,ref in enumerate(items[j:j+2]):
            task=ref['assignment']
            g=read(_binding(ROOT,ref))
            log=g['log']
            states=replay(log)
            moves.append(log['moves'])
            side=task['producer']
            options=[]
            for k in range(16+side,len(states)-1,2):
                state=states[k]
                assert g['turns'][k-16]['player']==('H0','M1')[a]
                family=_family(Position.from_dict(state))
                if family in blocked or family in seen[a]:
                    continue
                seen[a].add(family)
                value=state['side']*log['result']['winner']
                options.append(dict(id=digest(state),state=state,offset=k,family=family,
                    mc=[int(value==x) for x in (1,-1,0)],path=ref['path'],sha256=ref['sha256'],
                    source=task['id'],opponent=task['opponent'],color=side))
            pair.append(options)
        div=next((k for k,(x,y) in enumerate(zip(*moves)) if x!=y),None)
        diagnostics.append(dict(slot=j//2,capacity=list(map(len,pair)),same=moves[0]==moves[1],first_difference=div))
        slots[task['opponent'],side].append(pair)
    write_rows(D/('pilot.jsonl' if pilot else 'supply.jsonl'),diagnostics)
    capacity={str(k):sum(min(24,len(a),len(b)) for a,b in v) for k,v in slots.items()}
    summary=dict(games=len(items),capacity=capacity,identical=sum(d['same'] for d in diagnostics),
        short=sum(min(d['capacity'])<16 for d in diagnostics))
    if pilot:
        # Total effective seconds at the start of this phase, excluding downtime.
        elapsed=active()-read(BASE/'P0.done.json')['elapsed']
        estimate=1.25*(elapsed*15+2688*read(BASE/'P0.done.json')['seconds']/864+900)
        summary.update(elapsed=elapsed,estimate=estimate,remaining=DEADLINE-time.time())
        summary['optional']=summary['remaining']>=estimate+2400
        return summary
    size=next((n for n in (8192,4096) if all(capacity[str(k)]>=n*len(v)//512 for k,v in slots.items())),0)
    if not size:
        _write(BASE/'halt.json',dict(reason='insufficient_supply',**summary))
        return summary
    selected=[[],[]]
    rng=random.Random(SEED)
    for key,pairs in slots.items():
        quota=size*len(pairs)//512
        caps=[min(24,len(a),len(b)) for a,b in pairs]
        counts=[min(size//512,c) for c in caps]
        while sum(counts)<quota:
            for i,c in enumerate(caps):
                if counts[i]<c and sum(counts)<quota:
                    counts[i]+=1
        for pair,n in zip(pairs,counts):
            for a,options in enumerate(pair):
                for k in range(n):
                    selected[a].append(options[rng.randrange(k*len(options)//n,(k+1)*len(options)//n)])
    pools={}
    for name,ds in zip((CONTROL,RL),selected):
        assert len({r['family'] for r in ds})==len(ds)==size
        file=D/(name+'.jsonl')
        write_rows(file,ds)
        pools[name]=bound(ROOT,file)
        summary[name]=dict(contributors=len(set(r['source'] for r in ds)),
            wld=[sum(r['mc'][k] for r in ds) for k in range(3)],
            ply_bins=Counter(r['offset']//50 for r in ds))
    summary.update(pools=pools,size=size,shared=len(set(r['family'] for r in selected[0])&
                                                 set(r['family'] for r in selected[1])))
    return summary


def active():
    return read(BASE/'status.json')['used']


def train(name,pool,steps,teacher,initial,devs,seed):
    folder=T/name
    folder.mkdir(exist_ok=True)
    model=RelationNetwork(SPEC,seed=seed)
    model.load_state_dict(initial)
    expected=weight_hash(model)
    opt=torch.optim.Adam(model.parameters(),lr=5e-5)
    order=list(range(steps*16))
    random.Random(seed+500).shuffle(order)
    samples=[record(pool[i],pool[i]['mc']) for i in order]
    x,y,_=tensors(samples,SPEC)
    indexes=[]
    for delta,split in [(19,(3,1)),(71,(12,4))]:
        cfg={**PARENT['training'],'steps':steps,'domain_batch':dict(brainking=split[0],npz_restart=split[1])}
        indexes.append(batches(teacher,cfg,seed+delta,True))
    idx=torch.cat(indexes,dim=1) if name==S else indexes[0]
    if name=='MC-H0':
        saved=read(C11/'training/fit-1730/sampler.json')
        assert saved['anchor']==idx.tolist() and saved['indices']['G8192']==[order[i:i+16] for i in range(0,len(order),16)]
        assert saved['teacher_row_ids']==[r['id'] for r in teacher]
    teachers=[teacher[int(k)] for k in idx.flatten()]
    tx,ty,_=tensors(teachers,SPEC)
    plan=dict(roots=[] if name==S else [pool[i]['id'] for i in order],
              teacher=[r['id'] for r in teachers],targets=[] if name==S else y.tolist())
    immutable(folder/'sampling.json',plan)
    identity=dict(start=expected,sampler=bound(ROOT,folder/'sampling.json'),steps=steps,lr=5e-5,
                  arm=name,seed=seed,torch=str(torch.__version__),config=bound(ROOT,CONFIG))
    immutable(folder/'config.json',identity)
    torch.manual_seed(seed)
    first=0
    trace=[]
    diagnostics=[]
    checkpoints=sorted(folder.glob('step-*.pt'))
    if checkpoints:
        state=torch.load(checkpoints[-1],map_location='cpu',weights_only=True)
        assert state['binding']==identity
        model.load_state_dict(state['model'],strict=True)
        opt.load_state_dict(state['optimizer'])
        torch.random.set_rng_state(state['torch_rng'])
        first,trace,diagnostics=state['step'],state['curve'],state['gradient']
    print(name,'resume at',first,flush=True)
    for i in range(first,steps):
        k=idx.shape[1]
        a=slice(i*k,(i+1)*k)
        b=slice(i*16,(i+1)*16)
        opt.zero_grad(set_to_none=True)
        loss=losses(model(*(v[a] for v in tx)),ty[a])[0]
        if name!=S:
            loss=.15*loss+.85*losses(model(*(v[b] for v in x)),y[b])[0]
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        trace.append(loss.item())
        progress(arm=name,step=i+1,steps=steps)
        if (i+1)%32==0 or i+1==steps or STOP.exists():
            if (i+1)%32==0:
                diagnostics.append(dict(step=i+1,drift=sum(float((v-initial[k]).square().sum())
                    for k,v in model.state_dict().items())**.5,
                    scores={key:scores(model,data,None) for key,data in devs.items()}))
            save_checkpoint(folder,model,opt,i+1,identity,trace,diagnostics,[],ROOT)
            guard()
    h=weight_hash(model)
    path=folder/'portable.json'
    error=verified_export(path,model,dict(weights_sha256=h,**identity),x,samples[:32])
    result=dict(hash=h,portable=bound(ROOT,path),error=error,trace=trace,curve=diagnostics,
                checkpoint=bound(ROOT,folder/f'step-{steps:06d}.pt'))
    immutable(folder/'result.json',result)
    return result['portable']


def fit(players,optional=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    teacher,old_dev,_=supervised_rows(ROOT,PARENT)
    devs=dict(teacher=tensors(old_dev,SPEC),autonomous=tensors([record(r,r['z']) for r in rows('dev')],SPEC))
    ds=rows('G8192')
    if optional:
        init,_=starting_weights(ROOT,PARENT)
        net=RelationNetwork(SPEC,seed=1730)
        net.load_state_dict(init)
        for i in range(0,len(ds),128):
            guard()
            group=ds[i:i+128]
            x=tensors([record(r,r['mc']) for r in group],SPEC)[0]
            with torch.no_grad():
                pred=net(*x).softmax(1).tolist()
            for r,p in zip(group,pred):
                if r['remaining']>8:
                    r['mc']=[.75*z+.25*v for z,v in zip(r['mc'],p)]
        players['MC-H0']=train('MC-H0',ds,512,teacher,init,devs,1730)
        return
    meta=read(BASE/'P3.done.json')
    init=torch.load(CP,map_location='cpu',weights_only=True)['model']
    base=RelationNetwork(SPEC,seed=SEED)
    base.load_state_dict(init)
    assert weight_hash(base)==read(_binding(ROOT,players['M1']))['provenance']['weights_sha256']
    n=meta['size']
    if n==4096:
        rng=random.Random(SEED)
        ds=[r for source in ('C5','C8') for r in rng.sample([x for x in ds if x['source']==source],
                                                             3072 if source=='C5' else 1024)]
    for arm in (RL,CONTROL,OLDARM,S):
        guard()
        data=list(read_jsonl(_binding(ROOT,meta['pools'][arm]))) if arm in (CONTROL,RL) else ds
        players[arm]=train(arm,data,n//16,teacher,init,devs,SEED)
    new={k:players[k] for k in ('H0','M1',RL,CONTROL,OLDARM,S)}
    return dict(roster=new,tactics=tactics(ROOT,T,PREV,C6,new))

def execute(stage,players):
    if stage in ('pilot','P3'):
        return production(players,stage=='pilot')
    if stage=='P4':
        return fit(players)
    if stage=='P5':
        trained=read(BASE/'P4.done.json')
        r=evaluation(stage,trained['roster'])
        primary=r['pairs'][RL+'/'+CONTROL]
        gates={'source':primary['ci95'][0]>.5,
               'tactics':all(trained['tactics']['guards'][k] for k in (RL,'H0','M1'))}
        for opp in ('H0','M1'):
            key=RL+'/'+opp
            gates[key]=r['pairs'][key]['ci95'][0]>.5
            gates['Misty '+key]=r['paired'][key]['ci95'][0]>-.05
        return dict(valid=r['valid'],primary=primary,gates=gates,review_next=all(gates.values()))
    if stage=='P1':
        choice=BASE/'optional.json'
        if not choice.exists():
            left=DEADLINE-time.time()
            _write(choice,dict(run=read(BASE/'pilot.done.json')['optional'] and left>=2400,available=left))
        if not read(choice)['run']:
            return dict(skipped='projected budget')
        fit(players,True)
        return dict(valid=evaluation('P1',players)['valid'])
    if stage=='archive':
        return archive()
    raise ValueError(stage)


def archive():
    import csv,zipfile,subprocess
    from .c11_stats import analyze
    from .c11_matches import table
    halted=(BASE/'halt.json').exists()
    result={'formal_model':'H0','halted':halted,'elapsed_before_archive':active()}
    lines=['# C12 新经验增益验证','运行编号 20261214-v1。正式模型保留 H0。']
    for label in ['halt','P0.done','pilot.done','P3.done','P5.done','P1.done']:
        if (BASE/(label+'.json')).exists():
            result[label]=read(BASE/(label+'.json'))
    if halted:
        lines.append('提前停止。原因见 halt.json。')
    else:
        outcome=result['P5.done']
        primary=outcome['primary']
        lines.append(f"每组自主局面 {result['P3.done']['size']} 个。M2-RL 对 M2-Control 得分 {primary['mean']:.2%}，95% 区间 {primary['ci95'][0]:.2%} 至 {primary['ci95'][1]:.2%}。")
        lines.append('建议独立复验后再考虑第三代。' if outcome['review_next'] else '尚未满足第三代复验全部门槛。')
        lines.append('未通过项目为 '+str([k for k,v in outcome['gates'].items() if not v]))
        lines.append('本次仅一个训练种子与一个采集批次。区间只反映固定模型的开局波动。')
    for stage in ('P0','P5','P1'):
        d=EV/stage
        if not (d/'games.csv').exists():
            continue
        check=analyze(d/'games.csv',73412)
        saved=read(d/'summary.json')
        assert all(saved[k]==v for k,v in check.items())
        lines.extend(['','## '+stage,'','|对阵|胜和负|得分|95% 区间|','|---|---|---|---|'])
        for pair,x in sorted(check['pairs'].items()):
            lines.append(f"|{pair}|{x['wins']}/{x['draws']}/{x['losses']}|{x['mean']:.2%}|{x['ci95'][0]:.2%} 至 {x['ci95'][1]:.2%}|")
        if check['paired']:
            table(d/'paired.csv',[dict(pair=k,gap=v['mean'],low=v['ci95'][0],high=v['ci95'][1])
                                  for k,v in check['paired'].items()])
    _write(BASE/'result.json',result)
    (BASE/'C12-AI-brief.md').write_text('\n\n'.join(lines[:2])+'\n\n'+'\n'.join(lines[2:])+'\n')
    (BASE/'source.diff').write_bytes(subprocess.check_output(['git','diff','f60b66c','HEAD'],cwd=ROOT))
    reports=[]
    for lite in (True,False):
        name='C12-AI-lite.zip' if lite else 'C12-full.zip'
        temp=BASE/(name+'.part')
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            hashes=[]
            for p in sorted(BASE.rglob('*')):
                guard()
                if not p.is_file() or p.suffix not in ('.json','.jsonl','.csv','.md','.diff','.pt','.log'):
                    continue
                rel=p.relative_to(BASE).as_posix()
                if rel in ('status.json','progress.json'):
                    continue
                if lite and (p.suffix=='.pt' or p.name in ('portable.json','historical.json','training-families.json')
                             or (rel.startswith('evaluation/') and rel.count('/')>=3)):
                    continue
                raw=p.read_bytes()
                z.writestr(rel,raw)
                hashes.append(hashlib.sha256(raw).hexdigest()+'  '+rel)
            z.writestr('manifest.sha256','\n'.join(hashes)+'\n')
        with zipfile.ZipFile(temp) as z:
            assert z.testzip() is None
        dest=BASE/name
        temp.replace(dest)
        reports.append(dict(**bound(ROOT,dest),bytes=dest.stat().st_size))
    return dict(files=reports)
