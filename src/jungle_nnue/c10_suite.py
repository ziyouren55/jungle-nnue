"""Post-replication C10 protocol. All selection ends before schedule C."""
import time,os,sys,traceback,subprocess,json,resource
from .c10_history import (ROOT,CONFIG,CFG,BASE,P,A,DATA,C9,read,read_jsonl,write_rows,bound,_binding,_write,
    status,committed_config,downstream,play,evaluators)
from .c10_training import train
from .c10_diagnosis import diagnose
from .c9_diagnosis import query
from .c6_tactics import prove_tactic
from .c3_rollouts import rules_families
from .engine.verification import replay
from .engine.context import observation
from .engine.rules import Position
from .c4_training import scores
from .c8_training import record
from .pikafish_transfer.relation_model import tensors,RelationNetwork
from .c3_rollouts import MODEL_SPEC
import torch

def event(stage,**kw):
    status(stage,**kw)
    with (P/'decisions.jsonl').open('a') as f:
        print(json.dumps(dict(stage=stage,time=time.time(),**kw)),file=f)

def data(name):
    return list(read_jsonl(_binding(ROOT,read(DATA/'datasets.json')[name])))

def fit(run,lr,pools,arms,seed=1729,phase=None,legacy=False,steps=512):
    ident=(phase or lr)+'-'+str(seed)
    event('training',phase=ident,arms=list(arms))
    path=BASE/'training'/ident/'result.json'
    if path.exists():
        result=read(path)
        assert result['passed'] and set(result['arms'])==set(arms)|{'S-C10'}
    else:
        result=train(ROOT,BASE,CFG,run,CONFIG,phase=ident,arms=arms,pools=pools,
            dev=data('dev'),seed=seed,goal=steps,cap=16,lr=CFG['learning_rates'][lr],legacy=legacy,
            deadline=run['deadline']-(7200 if seed==1729 else 1800))
    sampler=read(_binding(ROOT,result['binding']['sampler']))
    if not legacy:
        assert all(a==b[:4] and len(b)==20 for a,b in zip(sampler['anchor'],sampler['control']))
    for pool,rows in pools.items():
        seq=[v for batch in sampler['indices'][pool] for v in batch]
        for i in range(0,len(seq),len(rows)):
            block=seq[i:i+len(rows)]
            assert len(block)==len(set(block))
    for ref in result['players'].values():_binding(ROOT,ref)
    return {name.replace('S-C10','S-'+lr):ref for name,ref in result['players'].items()}

def recipe(arm):
    kind,lr=arm.split('-')
    return (dict(G2='G2048',G8='G8192',Narrow='Narrow',T8='G8192',T16='G8192')[kind],
        int(kind[1:]) if kind.startswith('T') else 8,.25 if kind.startswith('T') else 0)

def matrix(run,h0):
    screen={'H0':h0}
    for lr in ('N','L','M'):
        spare=run['deadline']-time.time()
        if lr=='M' and spare<11400:
            event('skip_medium',remaining=spare)
            continue
        kinds=['G2','G8']
        if lr=='L' and spare>=11700:kinds+=['Narrow','T8','T16']
        arms={k+'-'+lr:recipe(k+'-'+lr) for k in kinds}
        pools={k:data(k) for k in sorted({v[0] for v in arms.values()})}
        players=fit(run,lr,pools,arms)
        for name,ref in players.items():
            step=int(name.split('-')[-1])
            if step==512 or step==128 and not name.startswith('T'):screen[name]=ref
        if lr=='L' and spare>=14100:
            screen['G2-L-256']=players['G2-L-256']
            screen['S-L-256']=players['S-L-256']
    if run['deadline']-time.time()>=13700 and 'G2-L-256' in screen:
        extended=fit(run,'L',{'G8192':data('G8192')},{'G8-L':recipe('G8-L')},phase='two-pass',steps=1024)
        for arm in ('G8-L','S-L'):
            # Byte identity of exported provenance differs. Compare tensor hashes.
            assert read(_binding(ROOT,extended[arm+'-512']))['provenance']['weights_sha256']==read(_binding(ROOT,screen[arm+'-512']))['provenance']['weights_sha256']
            screen[arm+'-1024']=extended[arm+'-1024']
    return screen

def refs(name):
    if name in ('Low-MC','W-MC'):return [name.split('-')[0]+'-S']
    kind,lr,step=name.split('-')
    out=['S-'+lr+'-'+step]
    if kind.startswith('T'):out+=['G8-'+lr+'-'+step]
    return out

def choices(a,b):
    guards=read(A/'guards.json')['guards']
    history=[]
    for name in ('Low-MC','W-MC'):
        h,s=[a['pairings'][name+'/'+m]['score_fraction'] for m in ('H0',*refs(name))]
        if guards[name] and h>=.55 and s>=.50 and a['comparisons'][name+'-H0']['difference']>=-.05:
            history.append((-s,-h,name))
    qualified=[]
    for name in b['players']:
        if name=='H0' or name.startswith('S-'):continue
        deltas=[b['comparisons'][name+'-'+n]['difference'] for n in ['H0',*refs(name)]]
        h,s=deltas[:2]
        if b['tactics']['guards'][name] and min(h,s)>=-.05 and max(h,s)>=.05 and (len(deltas)==2 or deltas[2]>0):
            qualified.append((-s,-h,int(name.split('-')[-1]),name))
    current=[x[-1] for x in sorted(qualified)]
    previous=[x[-1] for x in sorted(history)]
    return current,previous

def retest(run,name):
    if name in ('Low-MC','W-MC'):
        low=name=='Low-MC'
        ds=[r for r in read_jsonl(C9/('data/R.jsonl' if low else 'data/W.jsonl')) if r['split']=='train']
        players=fit(run,'L' if low else 'N',{'legacy':ds},{name:('legacy',8,0)},1730,legacy=True,steps=128)
        return {name:players[name+'-128'],refs(name)[0]:players['S-L-128' if low else 'S-N-128']}
    kind,lr,step=name.split('-')
    arms={x.rsplit('-',1)[0]:recipe(x.rsplit('-',1)[0]) for x in [name,*refs(name)[1:]]}
    pools={p:data(p) for p in {v[0] for v in arms.values()}}
    models=fit(run,lr,pools,arms,1730,steps=max(512,int(step)))
    return {k:models[k] for k in [name,*refs(name)]}

def verdict(r,name):
    opp=['H0',*refs(name)]
    direct=[r['pairings'][name+'/'+key] for key in opp]
    external=[r['comparisons'][name+'-'+key] for key in opp[:2]]
    safe=r['tactics']['guards'][name] and r['passed']
    direction=safe and direct[0]['score_fraction']>=.55 and all(v['score_fraction']>.50 for v in direct[1:]) and all(x['difference']>=-.05 for x in external)
    cross=all(x['difference']>=0 and x['opening_bootstrap_95'][0]>-.05 for x in external)
    lower=all(v['opening_bootstrap_95'][0]>.5 for v in direct)
    return dict(direction=direction,external_guard=cross,intervals=lower,passed=direction and lower and cross,
                direct=direct,external=external,tactics=safe)

def holdout(players):
    models=evaluators(ROOT,players)
    evidence=[]
    for row in data('heldout'):
        s=row['state']
        pred={name:model.predict(observation(Position.from_dict(s))) for name,model in models[1].items()}
        evidence.append(dict(id=row['id'],group=row['group_id'],z=row['z'],pred=pred))
    write_rows(BASE/'evaluation/heldout.jsonl',evidence)
    cases=[]
    for row in data('heldout')[::4]:
        s=row['state']
        try:proof=prove_tactic(s,time.perf_counter()+.5)
        except ValueError as e:
            if 'time budget' not in str(e):raise
            proof=None
        cases.append(dict(id=row['id'],proof=proof,search=query(models,s,960)))
    write_rows(BASE/'evaluation/heldout-tactics.jsonl',cases)
    return {n:sum(1 for r in cases if r['proof'] and r['search']['H0']['move'] in r['proof']['acceptable']
                and r['search'][n]['move'] not in r['proof']['acceptable']) for n in players}

from .c3_rollouts import run_lane as original_lane

def bounded_lane(root, folder, tasks, openings, players, cfg, cpu, deadline):
    """Retain lane assignments, releasing model objects between opponents."""
    groups={}
    for task in tasks:
        ids=tuple(n for n in task['pair'] if n in players)
        groups.setdefault(ids,[]).append(task)
    for ids,group in groups.items():
        if time.time()>=deadline:break
        original_lane(root,folder,group,openings,{k:players[k] for k in ids},cfg,cpu,deadline)

def main():
    committed_config(ROOT,CONFIG)
    run=read(BASE/'run.json')
    assert run['config']==bound(ROOT,CONFIG)
    print('C10 suite waiting for verified history, original deadline',run['deadline'],flush=True)
    while not (P/'after-history.json').exists():
        if read(BASE/'status.json')['stage']=='history_error':raise RuntimeError('history interrupted')
        if time.time()>run['deadline']-10000:raise TimeoutError('historical replication missing')
        time.sleep(20)
    assert read(DATA/'audit.json')['passed']
    frozen=read(P/'after-history.json')
    a=read(A/'result.json')
    assert a['passed'] and len(a['games'])==1152
    for r in a['games']:_binding(ROOT,r)
    receipt=BASE/'evaluation/development/schedule.json'
    prior=P/'development-before-reboot.json'
    if prior.exists() or receipt.exists():
        old=read(prior if prior.exists() else receipt)
        saved=old['schedule']
        assert saved['openings']==read(_binding(ROOT,frozen['opening_sets']['development']))['games']
        for ref in read(P/'suite-inputs.json')['files']:_binding(ROOT,ref)
        players=saved['players']
        assert players['H0']==frozen['model'] and len(saved['tasks'])==648 and len(players)==27
        for ref in players.values():_binding(ROOT,ref)
        if receipt.exists():assert read(receipt)['schedule']==saved
        seconds=saved['seconds']
        event('resumed_development',previous=old['git_head'],games=len(saved['tasks']),deadline=run['deadline'])
    else:
        _write(P/'suite-inputs.json',dict(files=[bound(ROOT,p) for p in [A/'result.json',A/'guards.json',A/'model_bindings.json',
            DATA/'datasets.json',DATA/'audit.json',DATA/'source_manifest.json',P/'after-history.json',CONFIG]],
            code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
        event('history_verified',elapsed=time.time()-run['started'])
        players=matrix(run,frozen['model'])
        seconds=min(6100,int(run['deadline']-time.time()-7400))
    from . import c3_rollouts
    original=c3_rollouts.run_lane
    try:
        c3_rollouts.run_lane=bounded_lane
        dev=play(run,frozen,'development',players,(),seconds)
    finally:
        c3_rollouts.run_lane=original
    frozen=downstream(frozen,dev,'development')
    candidates,previous=choices(a,dev)
    name=(candidates+previous+['G8-L-512'])[0]
    qualified=bool(candidates or previous)
    roster={n:(players if name in players else a['players'])[n] for n in ['H0',name,*refs(name)]}
    selection=dict(candidate=name,development=candidates,history=previous,eligible=qualified,roster=roster,
            opening=frozen['opening_sets']['confirmation'],seconds_left=run['deadline']-time.time(),
            stats=bound(ROOT,ROOT/'src/jungle_nnue/c3_evaluation.py'),protocol=bound(ROOT,BASE/'plan.md'))
    selection_path=P/'selection.json'
    if selection_path.exists():
        saved=read(selection_path)
        assert all(saved[k]==v for k,v in selection.items() if k!='seconds_left')
    else:_write(selection_path,selection)
    event('locked',candidate=name,eligible=qualified)
    errors=holdout(roster)
    if run['deadline']-time.time()>8400:
        try:diagnose('history')
        except Exception:_write(BASE/'diagnosis/history_error.json',dict(error=traceback.format_exc()))
    direct=[(name,k) for k in ['H0',*refs(name)]]
    remaining=lambda:int(run['deadline']-time.time())
    one=play(run,frozen,'confirmation',roster,direct,min(6600,remaining()-1500))
    verdict1=verdict(one,name)
    verdict1['heldout_regressions']=errors[name]
    verdict1['passed'] &= errors[name]==0
    second=None
    reason='not_qualified_or_first_gate_failed'
    if qualified and verdict1['passed'] and remaining()>4100:
        frozen=downstream(frozen,one,'confirmation')
        roster2={'H0':frozen['model'],**retest(run,name)}
        duration=one['wall_seconds']
        if remaining()<duration*1.25+1550:
            old=read(_binding(ROOT,frozen['opening_sets']['second_confirmation']))
            target=P/'second-24.json'
            _write(target,{**old,'games':old['games'][:24]})
            frozen['opening_sets']['second_confirmation']=bound(ROOT,target)
        regression=holdout_second(roster2,name)
        two=play(run,frozen,'second_confirmation',roster2,direct,min(6500,remaining()-1200))
        second=verdict(two,name)
        second['heldout_regressions']=regression
        second['direction'] &= regression==0
        second['passed'] &= regression==0
        reason='completed'
    elif qualified and verdict1['passed']:reason='insufficient_second_seed_budget'
    result=dict(candidate=name,eligible=qualified,first=verdict1,second=second,second_reason=reason,
                recommendation=bool(qualified and verdict1['passed'] and second and second['passed']),official='H0',
                completed=time.time(),remaining=remaining(),history_rechecked=['Low-MC','W-MC'])
    _write(BASE/'result.json',result)
    return result

def holdout_second(players,name):
    checks={r['id']:r for r in read_jsonl(BASE/'evaluation/heldout-tactics.jsonl') if r['proof']}
    models=evaluators(ROOT,players)
    rows=[]
    for row in data('heldout'):
        if row['id'] in checks:
            case=checks[row['id']]
            ok=case['proof']['acceptable']
            results=query(models,row['state'],960)
            rows.append(dict(id=row['id'],results=results,regression=results['H0']['move'] in ok and results[name]['move'] not in ok))
    write_rows(BASE/'evaluation/second-heldout.jsonl',rows)
    return sum(r['regression'] for r in rows)

if __name__=='__main__':
    try:
        result=main()
        event('archiving',candidate=result['candidate'])
    except BaseException:
        event('interrupted',error=traceback.format_exc())
        raise
    finally:
        from .c10_export import export
        export()
    event('completed',candidate=result['candidate'],official='H0')
