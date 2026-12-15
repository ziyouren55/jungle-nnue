"""C11 reuse of exact C10 labels, sampler and frozen starting network."""
import hashlib,json,os,platform,shutil,subprocess,time,traceback
from collections import defaultdict,Counter
from pathlib import Path
import torch
from .c10_history import ROOT,BASE as OLD,CFG as PREV
from .c10_training import train
from .c3_rollouts import bound,read,rules_families,write_rows,evaluators,MODEL_SPEC
from .c3_training import starting_weights,read_jsonl
from .c3_evaluation import native_binding
from .c5_collection import run_receipt
from .c7_pipeline import tactics
from .c8_training import record
from .data.supervision_study import committed_config
from .engine.verification import replay,digest
from .restart_matches import _binding,_write,make_openings
from .pikafish_transfer.relation_model import RelationNetwork,tensors
from .value_training import weight_hash

CONFIG=ROOT/'configs/experiments/rl-c11/v1.json'
CFG=read(CONFIG)
BASE=ROOT/CFG['output']
P=BASE/'protocol'
D=BASE/'data'
T=BASE/'training'
HIST=OLD/'training/L-1729'
C6=read(_binding(ROOT,PREV['c6_config']))
PARENT=read(_binding(ROOT,C6['parent']))
NAMES={'MC':'G8-L','TD8':'T8-L','S':'S-C10'}
def status(stage,**kw):
    entry=dict(stage=stage,time=time.time(),pid=os.getpid(),**kw)
    print(entry,flush=True)
    _write(BASE/'status.json',entry)
    with (BASE/'events.jsonl').open('a') as f:print(json.dumps(entry),file=f)

def rows(name):
    return list(read_jsonl(_binding(ROOT,read(OLD/'data/datasets.json')[name])))

def pairs(seed,external=True):
    m,t,s=[f'{k}-{seed}' for k in NAMES]
    return [(m,'H0'),(m,s),(t,m),(t,'H0'),(t,s)]+([(n,'Misty-D4') for n in ('H0',m,t,s)] if external else [])

def schedule():
    a,b=pairs(1729),pairs(1730)
    return dict(probe=[('H0','Misty-D4'),('MC-1729','Misty-D4')],old=a[:3],new=b[:5],external=b[5:],
                extension=a[3:5]+a[6:],control=[('S-1729','H0'),('S-1730','H0')],F=pairs(1731))

def audit():
    ds=rows('G8192')
    old=read(HIST/'G8-L/result.json')['binding']
    targets={(r['arm'],r['root_id']):r['q'] for r in read_jsonl(_binding(ROOT,old['labels']))}
    cache=read(OLD/'data/bootstrap.json')
    assert cache['weights']==old['start_weights_sha256']
    groups=defaultdict(list)
    for r in ds:groups[r['path']].append(r)
    assert len(groups)==937 and len(ds)==len({r['id'] for r in ds})==len({r['family'] for r in ds})==8192
    assert len({r['group_id'] for r in ds})==480
    for key in ('dev','heldout','C5-dev'):
        other=rows(key)
        for attr in ('group_id','family'):
            assert not {r[attr] for r in ds}&{r[attr] for r in other}
    examples=defaultdict(list)
    for i,subset in enumerate(groups.values()):
        game=read(_binding(ROOT,subset[0]))
        states=replay(game['log'])
        for r in subset:
            offset=r['offset']
            s=states[offset]
            assert r['domain']=='train' and r['state']==s and digest(s)==r['id']
            if r['source']=='C8':assert 0<=r['replicate']<4
            else:assert game['turns'][offset-16]['player']=='H0'
            win=game['log']['result']['winner']*s['side']
            z=[int(win==x) for x in (1,-1,0)]
            k=digest(states[offset+8]) if offset+8<len(states)-1 else None
            assert k==r['future']['8'] and r['remaining']==len(states)-1-offset
            if k:assert states[offset+8]['side']==s['side']
            q=cache['predictions'][k] if k else z
            y=[.75*a+.25*b for a,b in zip(z,q)]
            assert r['mc']==z==targets['G8-L',r['id']] and q==r['td']['8'] and y==targets['T8-L',r['id']]
            r['y']=y
            sample=examples[(r['source'],bool(k))]
            if len(sample)<8:sample.append(dict(id=r['id'],offset=offset,log=game['log']))
        if i%200==0:print('replay',i,flush=True)
    write_rows(D/'sample_replay.jsonl',[v for group in examples.values() for v in group])
    write_rows(D/'G8192_index.jsonl',ds)
    write_rows(D/'targets.jsonl',[dict(id=r['id'],z=r['mc'],q8=r['td']['8'],y=r['y'],side=r['state']['side'],
          horizon=8,terminal=r['remaining']<=8,future=r['future']['8'],source=r['source'],sha=r['sha256']) for r in ds])
    ids=[r['id'] for r in ds]
    summary=dict(source=read(OLD/'data/datasets.json'),old_labels=old['labels'],rows=len(ds),paths=len(groups),
        groups=480,terminal=sum(r['remaining']<=8 for r in ds),cache=bound(ROOT,OLD/'data/bootstrap.json'),
        ordered=hashlib.sha256(''.join(ids).encode()).hexdigest(),unordered=hashlib.sha256(''.join(sorted(ids)).encode()).hexdigest(),
        targets=bound(ROOT,D/'targets.jsonl'),index=bound(ROOT,D/'G8192_index.jsonl'))
    _write(D/'frozen_G8192_manifest.json',summary)
    _write(D/'split_audit.json',dict(group_and_family_overlap=0,sources=Counter(r['source'] for r in ds),full_replay=True))

def openings():
    old=read(OLD/'protocol/inputs.json')
    blocked=set(read(OLD/'protocol/excluded.json'))
    train=set(read(_binding(ROOT,old['training_families'])))
    assert all(r['family'] in train for r in rows('G8192'))
    blocked.update(train)
    for ref in old['opening_sets'].values():
        for item in read(_binding(ROOT,ref))['games']:blocked.update(rules_families(replay(item['log'])))
    for path in sorted((OLD/'evaluation').glob('*/result.json')):
        print('excluding',path.parent.name,flush=True)
        for game in read(path)['games']:
            blocked.update(rules_families(replay(read(_binding(ROOT,game))['log'])))
    receipt={}
    for name,(seed,n) in CFG['openings'].items():
        o=make_openings(dict(opening_seed=seed,opening_count=n,opening_plies=16),blocked)
        for g in o['games']:
            f=rules_families(replay(g['log']))
            assert not f&blocked
            blocked.update(f)
        target=P/f'opening-{name}.json'
        _write(target,o)
        receipt[name]=bound(ROOT,target)
    _write(P/'opening-audit.json',dict(excluded_and_reserved=len(blocked),training=old['training_families'],prefix=8))
    _write(P/'openings.json',receipt)

def prepare(seed,run):
    out=T/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    status('checking_original' if seed==1729 else 'training',seed=seed)
    folder=HIST if seed==1729 else T/f'fit-{seed}'
    ds=rows('G8192')
    if seed!=1729 and not (folder/'result.json').exists():
        train(ROOT,BASE,PREV,run,CONFIG,phase=folder.name,arms={'G8-L':('G8192',8,0),'T8-L':('G8192',8,.25)},
              pools={'G8192':ds},dev=rows('dev'),seed=seed,goal=512,cap=1,lr=5e-5,deadline=run['deadline']-1500)
    s=read(folder/'sampler.json')
    prev=read(HIST/'sampler.json')
    ids=s['roots']['G8192']
    plan=s['indices']['G8192']
    assert ids==[r['id'] for r in ds] and sorted(sum(plan,[]))==list(range(8192))
    assert len(plan)==len(s['anchor'])==len(s['control'])==512 and s['teacher_row_ids']==prev['teacher_row_ids']
    assert all(len(x)==16 and len(a)==4 and len(c)==20 and c[:4]==a for x,a,c in zip(plan,s['anchor'],s['control']))
    if seed!=1729:assert plan!=prev['indices']['G8192'] and s['anchor']!=prev['anchor']
    labels={(r['arm'],r['root_id']):r['q'] for r in read_jsonl(folder/'labels.jsonl')}
    for r in read_jsonl(D/'targets.jsonl'):
        assert r['z']==labels['G8-L',r['id']] and r['y']==labels['T8-L',r['id']]
    roster={'H0':PARENT['model']}
    checkpoints={}
    for short,arm in NAMES.items():
        name=f'{short}-{seed}'
        result=read(folder/arm/'result.json')
        binding=result['binding']
        assert binding['seed']==seed and binding['steps']==512 and binding['learning_rate']==5e-5
        assert binding['sampler']==bound(ROOT,folder/'sampler.json') and binding['labels']==bound(ROOT,folder/'labels.jsonl')
        roster[name]=result['exports']['512']
        checkpoints[name]=result['checkpoints'][-1]
        if seed!=1729:assert result['weights_sha256']['512']!=read(HIST/arm/'result.json')['weights_sha256']['512']
        else:assert roster[name]==read(OLD/'protocol/selection.json')['roster']['S-L-512' if short=='S' else arm+'-512']
        dest=out/short
        dest.mkdir(exist_ok=True)
        _write(dest/'config.json',binding)
        _write(dest/'result.json',result)
        _write(dest/'checkpoints.json',dict(files=result['checkpoints'],portable=result['exports'],weights=result['weights_sha256']))
        write_rows(dest/'sampler.jsonl',[dict(step=i+1,seed=seed,arm=short,ordered_autonomous_ids=[] if short=='S' else [ids[j] for j in x],
             anchor_ids=[s['teacher_row_ids'][j] for j in s['anchor'][i]],extra_teacher_ids=[s['teacher_row_ids'][j] for j in s['control'][i][4:]] if short=='S' else []) for i,x in enumerate(plan)])
    assert roster['H0']==read(OLD/'protocol/selection.json')['roster']['H0']
    spec={**MODEL_SPEC,'hidden':512}
    torch.set_num_threads(PARENT['training']['torch_threads'])
    init,h=starting_weights(ROOT,PARENT)
    samples=[record(r,r['mc']) for r in rows('heldout')]
    xs=tensors(samples,spec)[0]
    portable=evaluators(ROOT,roster)[1]
    for name in roster:
        model=RelationNetwork(spec,seed=seed)
        model.load_state_dict(init if name=='H0' else torch.load(_binding(ROOT,checkpoints[name]),map_location='cpu',weights_only=True)['model'])
        assert weight_hash(model)==read(_binding(ROOT,roster[name]))['provenance']['weights_sha256']
        with torch.inference_mode():
            e=model(*xs).softmax(1).double()-torch.tensor([portable[name].predict(x) for x in samples],dtype=torch.float64)
        error=[e.abs().max().item(),(e[:,0]-e[:,1]).abs().max().item()]
        assert max(error)<1e-5
        _write((out if name=='H0' else out/name.split('-')[0])/'inference-check.json',dict(name=name,maximum=error,samples=len(samples)))
    status('tactics',seed=seed)
    guards=tactics(ROOT,out,PREV,C6,roster)
    assert guards['guards']['H0']
    _write(out/'guards.json',guards)
    _write(out/'roster.json',roster)
    return roster

def main():
    committed_config(ROOT,CONFIG)
    run=run_receipt(ROOT,BASE,CFG,CONFIG)
    for d in (P,D,T):d.mkdir(exist_ok=True)
    native_binding(ROOT,PARENT)
    for ref in CFG['bindings']:_binding(ROOT,ref)
    for name in ('plan.md','statistics.md'):shutil.copyfile(ROOT/'docs/experiments/rl-c11'/name,P/name)
    shutil.copyfile(CONFIG,P/'config.json')
    _write(P/'schedules.json',schedule())
    _write(P/'inputs.json',dict(bindings=CFG['bindings'],parent=PARENT,python=platform.python_version(),torch=str(torch.__version__),
         platform=platform.platform(),cpus=sorted(os.sched_getaffinity(0)),revision=run['initial_revision']))
    status('replay',deadline=run['deadline'])
    audit()
    prepare(1729,run)
    status('openings')
    openings()
    prepare(1730,run)
    status('prepared')
    _write(P/'ready.json',dict(time=time.time(),verified=True))

if __name__=='__main__':
    try:main()
    except BaseException:
        status('prepare_error',error=traceback.format_exc())
        raise
