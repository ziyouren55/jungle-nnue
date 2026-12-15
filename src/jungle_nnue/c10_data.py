"""C10 disjoint source recovery, nested coverage and fixed multi-step labels."""
from collections import defaultdict,Counter
import random,os,time,json
import torch
from .c10_history import ROOT,CONFIG,CFG,C9,OLD,BASE,DATA,P,A,read,read_jsonl,write_rows,bound,_binding,_write,committed_config
from .c3_rollouts import label,MODEL_SPEC,rules_families
from .c3_training import starting_weights
from .c8_training import record
from .c9_diagnosis import features
from .c9_targets import returns
from .data.grouping import GameGroups
from .engine.verification import replay,digest
from .engine.rules import Position
from .restart_matches import _family
from .pikafish_transfer.relation_model import RelationNetwork,tensors
from .value_training import weight_hash

def infer(states):
    c6=read(_binding(ROOT,CFG['c6_config']))
    parent=read(_binding(ROOT,c6['parent']))
    torch.set_num_threads(parent['training']['torch_threads'])
    init,h=starting_weights(ROOT,parent)
    spec={**MODEL_SPEC,'hidden':512}
    model=RelationNetwork(spec,seed=1729)
    model.load_state_dict(init)
    model.eval()
    keys=list(states)
    preds={}
    with torch.inference_mode():
        for i in range(0,len(keys),128):
            ks=keys[i:i+128]
            x=tensors([record({'state':states[k]},[0.,0.,1.]) for k in ks],spec)[0]
            preds.update(zip(ks,model(*x).softmax(1).tolist()))
    assert weight_hash(model)==h
    _write(DATA/'bootstrap.json',dict(weights=h,predictions=preds))
    return preds


def cycle_groups(by_group,rng):
    queue=[]
    for rows in by_group.values():rng.shuffle(rows)
    while by_group:
        keys=list(sorted(by_group))
        rng.shuffle(keys)
        for k in keys:
            queue.append(by_group[k].pop())
            if not by_group[k]:del by_group[k]
    return queue

def nested(first,second,total):
    # Fixed 3:1 composition including every 2048-state prefix.
    assert total%4==0 and len(first)>=total*3//4 and len(second)>=total//4
    return [x for i in range(total//4) for x in (*first[3*i:3*i+3],second[i])]

def profile(rows):
    by=Counter(x['group_id'] for x in rows)
    return dict(rows=len(rows),groups=len(by),effective_groups=len(rows)**2/sum(n*n for n in by.values()) if by else 0,
        games=len({x['game'] for x in rows}),paths=len({x['path'] for x in rows}),counts=by,
        source=Counter(x['source'] for x in rows),policy=Counter(x['opponent'] for x in rows),
        stage=Counter(str(min(4,x['state']['ply']//50)) for x in rows),side=Counter(x['state']['side'] for x in rows),
        ending=Counter(x['ending'] for x in rows),wld=Counter('WLD'[x['mc'].index(1)] for x in rows))

def build():
    rng=random.Random(1729)
    DATA.mkdir(exist_ok=True)
    c6=read(_binding(ROOT,CFG['c6_config']))
    prod=read(_binding(ROOT,c6['c5_production']))
    assignment=read(_binding(ROOT,read(_binding(ROOT,c6['c5_dataset']))['assignment']))
    sources=list(read_jsonl(_binding(ROOT,prod['game_index'])))
    index=OLD/'rollouts/main-index.jsonl'
    c8=list(read_jsonl(index))
    assert len(c8)==1280 and len(sources)==640
    _write(DATA/'source_manifest.json',dict(c5=prod['game_index'],c8=bound(ROOT,index),
        c9={f:bound(ROOT,C9/f'data/{f}.jsonl') for f in ('R','W','W-dev','holdout')},
        c5_split=read(_binding(ROOT,c6['c5_dataset']))['assignment'],model=read(C9/'protocol/inputs.json')['model']))
    link=GameGroups()
    paths={}
    records=[]
    rootgames=set()
    raw=Counter()
    def add(ref,game,source,policy,rep=None):
        log=read(_binding(ROOT,ref))
        states=replay(log['log'])
        winner=log['log']['result']['winner']
        assert winner in (-1,0,1)
        if source=='C5':
            assert log['status']=='terminal' and len(log['turns'])==len(states)-17
            ids=[i+16 for i,t in enumerate(log['turns']) if t['player']=='H0']
            assert all(log['assignment']['players'][int(states[i]['side']==-1)]=='H0' for i in ids)
            raw[assignment[game][1]]+=len(ids)
        else:
            assert ref['verified'] and winner==ref['winner'] and ref['policy_id']=='low'
            assert ref['model_sha256']==read(C9/'protocol/inputs.json')['model']['sha256']
            assert states[0]==paths[ref['source_game']['path']][states[0]['ply']]
            assert ref['split']==assignment[game][1]
            ids=list(range(1,len(states)-1)) if rep<4 else []
            rootgames.add(game)
        families=[_family(Position.from_dict(s)) for s in states]
        for f in families[9 if source=='C5' else 0:]:link.add(game,f)
        paths[ref['path']]=states
        records.append(dict(path=ref['path'],sha256=ref['sha256'],game=game,source=source,opponent=policy,
            replicate=rep,root=ref.get('root_id'),ending=log['log']['result']['reason'],winner=winner,
            split=assignment[game][1],ids=ids,families=families))
        if len(records)%200==0: print('replay',len(records),flush=True)
    for s in sources:add(s['game'],s['id'],'C5',s['opponent'])
    for r in c8:add(r,r['source_game_id'],'C8','H0-explore',r['replicate_id'])
    assert raw=={'train':59560,'dev':11504}
    components=link.components()
    gid={g:k for k,vs in components.items() for g in vs}
    assert set(gid)==set(assignment)
    # Reconstruct observed evaluation states separately from training protection.
    forbidden=set()
    for folder in (OLD,C9):
        for path in sorted((folder/'evaluation').glob('*/result.json')):
            for item in read(path)['games']:
                forbidden.update(rules_families(replay(read(_binding(ROOT,item))['log'])))
    for ref in CFG['history']:
        for item in read(_binding(ROOT,ref))['games']:
            forbidden.update(rules_families(replay(read(_binding(ROOT,item))['log'])))
    conflict={gid[link.board_owner[f]] for f in forbidden if f in link.board_owner}
    split={}
    for k,vs in components.items():
        domains={assignment[g][1] for g in vs}
        split[k]='excluded' if len(domains)!=1 or k in conflict else next(iter(domains))
    fresh=[k for k,v in sorted(components.items()) if split[k]=='train' and not rootgames.intersection(v)]
    rng.shuffle(fresh)
    for k in fresh[:48]:split[k]='newdev'
    for k in fresh[48:64]:split[k]='holdout'
    write_rows(DATA/'groups.jsonl',[dict(group=k,games=v,split=split[k]) for k,v in sorted(components.items())])
    for r in records:
        r['group_id']=gid[r['game']]
        r['domain']=split[r['group_id']]
    write_rows(DATA/'replays.jsonl',({k:v for k,v in x.items() if k!='families'} for x in records))
    def choose(gap):
        seen=set()
        pools=defaultdict(lambda:defaultdict(list))
        for rec in records:
            domain=rec['domain']
            if domain not in ('train','newdev','holdout','dev'):continue
            if domain!='train' and rec['source']=='C8':continue
            key=rec['source'] if domain=='train' else domain
            states=paths[rec['path']]
            last=-gap
            ids=rec['ids']
            start=rng.randrange(min(len(ids),max(1,gap//2))) if ids else 0
            for i in ids[start:]:
                f=rec['families'][i]
                if i-last<gap or f in seen:continue
                seen.add(f)
                last=i
                s=states[i]
                z=label(rec['winner'],s['side'])
                row={k:v for k,v in rec.items() if k not in ('families','ids')}
                row.update(id=digest(s),state=s,family=f,offset=i,remaining=len(states)-1-i,mc=z,z=z)
                pools[key][rec['group_id']].append(row)
        return {k:cycle_groups(v,rng) for k,v in pools.items()}
    gap=4
    pools=choose(gap)
    if len(pools['C5'])<6144 or len(pools['C8'])<2048 or len(pools['newdev'])<512:
        gap=2
        pools=choose(gap)
    size=next(n for n in (8192,4096,2048) if len(pools['C5'])>=n*3//4 and len(pools['C8'])>=n//4)
    g=nested(pools['C5'],pools['C8'],size)
    dev=pools['newdev'][:1024]
    held=pools['holdout'][:256]
    olddev=pools['dev'][:1024]
    assert dev and held and len({r['family'] for r in g+dev+held+olddev})==len(g+dev+held+olddev)
    assert not {r['group_id'] for r in g}&{r['group_id'] for r in dev+held+olddev}
    narrow=[]
    smallgroups=sorted({r['group_id'] for r in g[:2048]})
    rng.shuffle(smallgroups)
    subset=set(smallgroups[:(len(smallgroups)-1)//2])
    a,b=([r for r in pools[k] if r['group_id'] in subset] for k in ('C5','C8'))
    if len(a)>=1536 and len(b)>=512:
        narrow=nested(a,b,2048)
    sets={'G2048':g[:2048],f'G{size}':g,'dev':dev,'heldout':held,'C5-dev':olddev}
    if narrow:sets['Narrow']=narrow
    future={}
    unique={r['id']:r for arr in sets.values() for r in arr}
    for row in unique.values():
        states=paths[row['path']]
        for n in (0,8,16):
            i=row['offset']+n
            if i<len(states)-1:future[digest(states[i])]=states[i]
    print('supply',size, len(dev),len(held),len(narrow),len(future),flush=True)
    predictions=infer(future)
    for row in unique.values():
        states=paths[row['path']]
        row['flags']=features(row['state'])
        row['static']=predictions[row['id']]
        row['td']={}
        row['future']={}
        for n in (8,16):
            q,k=returns(states,row['offset'],row['winner'],n,predictions)
            row['td'][str(n)]=q
            row['future'][str(n)]=k
    write_rows(DATA/'td_targets.jsonl',({k:r[k] for k in ('id','mc','td','future','source','path','offset')} for r in g))
    for name,rows in sets.items():write_rows(DATA/(name+'.jsonl'),rows)
    _write(DATA/'datasets.json',{name:bound(ROOT,DATA/(name+'.jsonl')) for name in sets})
    report=dict(raw_h0=raw,trajectories=len(records),gap=gap,groups=Counter(split.values()),excluded=sorted(conflict),
        size=size,supply={k:len(v) for k,v in pools.items()},profiles={k:profile(v) for k,v in sets.items()},
        completed=time.time(),passed=True)
    _write(DATA/'audit.json',report)
    print('audit passed',report['supply'],report['groups'],flush=True)

if __name__=='__main__':
    committed_config(ROOT,CONFIG)
    os.sched_setaffinity(0,{20,22})
    build()
