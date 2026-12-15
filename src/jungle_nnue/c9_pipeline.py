"""C9 matched continuation, screening and prospective confirmation."""
import os,subprocess,time,traceback,shutil
from .c9_diagnosis import ROOT,CONFIG,BASE,OLD,D,CFG,query,correct
from .c9_targets import DATA,T
from .c9_training import train
from .c3_rollouts import bound,read,write_rows,evaluators,rules_families
from .c3_training import read_jsonl
from .c6_evaluation import protection
from .c7_pipeline import matches
from .data.supervision_study import committed_config
from .engine.rules import Position
from .engine.verification import replay
from .restart_matches import _binding,_family,_write,make_openings
from .c6_tactics import prove_tactic

def freeze(root,base,cfg):
    folder = base/'protocol'
    folder.mkdir(exist_ok=True)
    receipt = folder/'inputs.json'
    if receipt.is_file():
        saved = read(receipt)
        for ref in (*saved['opening_sets'].values(),saved['training_families'],saved['model'],saved['native']):
            _binding(root,ref)
        return saved
    c6 = read(_binding(root,cfg['c6_config']))
    parent = read(_binding(root,c6['parent']))
    c7 = read(_binding(root,cfg['c7_frozen']))
    protected, sampling = protection(root,c6,cfg['history'])
    for ref in c7['opening_sets'].values():
        for item in read(_binding(root,ref))['games']:
            protected.update(rules_families(replay(item['log'])))
    # Include already observed C7 soft-WLD continuation boards in opening exclusions.
    for item in read_jsonl(_binding(root,cfg['c7_soft_index'])):
        old = read(_binding(root,item))
        protected.update(_family(Position.from_dict(state)) for state in replay(old['log']))
    for path in sorted((OLD/'evaluation').glob('*/result.json')):
        for item in read(path)['games']:
            protected.update(rules_families(replay(read(_binding(root,item))['log'])))
    for file in (OLD/'rollouts').glob('*-index.jsonl'):
        for ref in read_jsonl(file):
            protected.update(read(_binding(root,ref))['families'])
    sampling.update(read(DATA/'families.json'))
    protected.update(sampling)
    opening_sets = {}
    for name,(seed,n) in cfg['openings'].items():
        settings = {'opening_seed':seed,'opening_count':n,'opening_plies':16}
        opening = make_openings(settings,protected)
        for item in opening['games']:
            protected.update(rules_families(replay(item['log'])))
        target = folder/f'opening-{name}.json'
        _write(target,opening)
        opening_sets[name] = bound(root,target)
    path = folder/'historical-training-families.json'
    _write(path,sorted(sampling))
    result = {'opening_sets':opening_sets,'training_families':bound(root,path),
              'model':c7['players']['H0'],'native':parent['native_binary'],
              'history':cfg['history'],'protected_families':len(protected),'rules':parent['rules'],
              'git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()}
    _write(receipt,result)
    return result



def status(stage,**extra):
    print('C9',stage,extra,flush=True)
    _write(BASE/'status.json',dict(stage=stage,updated=time.time(),pid=os.getpid(),**extra))

def fitting(run,seed,second=None):
    roots=list(read_jsonl(DATA/'R.jsonl'))
    wide=list(read_jsonl(DATA/'W.jsonl'))
    dev=list(read_jsonl(DATA/'W-dev.jsonl'))
    a=[r for r in roots if r['split']=='train']
    b=[r for r in roots if r['split']=='dev']
    assert len(a)==128 and len(b)==32
    players={}
    def fit(phase,arms,pools,validation,lr=2e-4):
        status('training',phase=phase,seed=seed)
        result=train(ROOT,BASE,CFG,run,CONFIG,phase=phase+str(seed),arms=arms,pools=pools,dev=validation,
                     seed=seed,goal=128,cap=16,lr=lr)
        for key,value in result['players'].items():
            players[(phase+'-S' if key.startswith('S-C9') else key.rsplit('-',1)[0])+'-'+key.rsplit('-',1)[1]]=value
        return result
    if not second or second.startswith('R'):
        arms={'R-MC':('main',4,0),'R-T4-25':('main',4,.25),'R-T4-50':('main',4,.5),'R-T8-50':('main',8,.5)}
        if second:arms={k:v for k,v in arms.items() if k in ('R-MC',second.rsplit('-',1)[0])}
        result=fit('R',arms,{'main':a},b)
        if not second:
            assert read(_binding(ROOT,result['binding']['sampler']))==read(OLD/'training/main/sampler.json')
            for n,m in [('R-MC','MC4'),('S-C9','S-C8')]:
                hashes=read(_binding(ROOT,result['arms'][n]))['weights_sha256']
                assert hashes==read(OLD/f'training/main/{m}/result.json')['weights_sha256'],(n,hashes)
            print('C8 MC4 and S: identical sampler and weights at 64/128',flush=True)
            fit('Low',{'Low-MC':('main',4,0)},{'main':a},b,5e-5)
    if wide and (not second or second.startswith('W')):
        pools={'wide':wide}
        arms={'W-MC':('wide',4,0),'W-T4-25':('wide',4,.25)}
        if len(wide)>512 and not second:
            pools['small']=wide[:512]
            arms['W-small']=('small',4,0)
        fit('W',arms,pools,dev)
    return players

def evaluate(run,frozen,stage,roster,seconds,direct=()):
    status('playing',schedule=stage,players=list(roster))
    result=matches(ROOT,BASE,CFG,run,frozen,stage,roster,direct,seconds=seconds,tactical=stage!='probe')
    if not result['passed']:raise ValueError((stage,result.get('status'),result.get('training_overlap_games')))
    print(stage,len(result['games']),result['wall_seconds'],flush=True)
    return result

def downstream(frozen,report,stage):
    seen=set(read(_binding(ROOT,frozen['training_families'])))
    for r in report['games']:
        seen.update(rules_families(replay(read(_binding(ROOT,r))['log'])))
    path=BASE/'protocol'/f'protected-after-{stage}.json'
    _write(path,sorted(seen))
    return {**frozen,'training_families':bound(ROOT,path)}

def select(report):
    options=[]
    for name in ['R-T4-25-64','R-T4-50-64','R-T8-50-64','W-T4-25-128']:
        if name not in report['players']:continue
        mc,s=controls(name)
        gains=[report['comparisons'][name+'-'+n]['difference'] for n in (mc,s,'H0')]
        if report['tactics']['guards'][name] and gains[0]>=.05 and min(gains[1:])>=-.05:
            options.append((gains[0],name))
    return sorted(options,key=lambda r:(-r[0],r[1]))

def controls(name):
    step=name.rsplit('-',1)[1]
    return name[0]+'-MC-'+step,name[0]+'-S-'+step

def confirmation(run,frozen,roster,name,stage):
    refs=(*controls(name),'H0')
    seconds=min(8500 if stage=='confirmation' else 5000,int(run['deadline']-time.time()-900))
    if seconds<1200:raise TimeoutError('confirmation reserve')
    result=evaluate(run,frozen,stage,roster,seconds,tuple((name,n) for n in refs))
    direct=[result['pairings'][name+'/'+n] for n in refs]
    ext=result['comparisons'][name+'-H0']
    gate=(all(r['opening_bootstrap_95'][0]>.5 for r in direct) and direct[-1]['score_fraction']>=.55
          and ext['difference']>=0 and result['tactics']['guards'][name])
    return result,gate

def capabilities(roster):
    models=evaluators(ROOT,roster)
    data=[]
    for r in read_jsonl(DATA/'holdout.jsonl'):
        s=r['state']
        try:proof=prove_tactic(s,time.perf_counter()+1.5)
        except ValueError as e:
            if 'time budget' not in str(e):raise
            proof=None
        data.append(dict(id=r['id'],group=r['group_id'],proof=proof,results=query(models,s,960)))
    write_rows(D/'holdout-results.jsonl',data)

def main():
    cfg=committed_config(ROOT,CONFIG)
    run=read(BASE/'run.json')
    assert bound(ROOT,CONFIG)==run['config']
    status('freezing')
    frozen=freeze(ROOT,BASE,cfg)
    for path in [D/'result.json',T/'result.json']:
        while not path.exists():
            if time.time()>run['started']+7800:raise TimeoutError(str(path))
            time.sleep(5)
    assert read(D/'result.json')['guards']['guards']['H0']
    h={'H0':frozen['model']}
    probe=evaluate(run,frozen,'probe',h,600)
    frozen=downstream(frozen,probe,'probe')
    players=fitting(run,1729)
    screen={**h,**{k:v for k,v in players.items() if (k.startswith('W') and k.endswith('-128')) or
                      (not k.startswith('W') and k.endswith('-64')) or k in ('R-MC-128','Low-MC-128')}}
    dev=evaluate(run,frozen,'development',screen,4800)
    frozen=downstream(frozen,dev,'development')
    choices=select(dev)
    name=choices[0][1] if choices else 'R-T4-25-64'
    roster={k:screen[k] for k in (name,*controls(name),'H0')}
    _write(BASE/'protocol/selection.json',dict(candidate=name,qualified=choices,roster=roster))
    status('holdout',candidate=name,qualified=bool(choices))
    capabilities(roster)
    models=evaluators(ROOT,roster)
    repair=[]
    for path in sorted((D/'search').glob('*.json')):
        r=read(path)
        results=query(models,r['state'],960)
        repair.append(dict(case=path.stem,key=r['key'],grade=r['grade'],results=results,
                           correct={n:correct(r,v['move']) for n,v in results.items()}))
    write_rows(D/'repair.jsonl',repair)
    del models
    first,gate=confirmation(run,frozen,roster,name,'confirmation')
    second=None
    if gate and choices and time.time()+5500<run['deadline']:
        frozen=downstream(frozen,first,'confirmation')
        new={**h,**fitting(run,1730,name)}
        res,_=confirmation(run,frozen,{k:new[k] for k in roster},name,'second_confirmation')
        second=all(res['pairings'][name+'/'+n]['score_fraction']>.5 for n in (*controls(name),'H0')) and res['tactics']['guards'][name]
    return dict(candidate=name,qualified=choices,first_gate=gate,second_direction=second,official='H0',
                research_candidate=bool(choices and gate and second),completed=time.time())

if __name__=='__main__':
    try:
        result=main()
        _write(BASE/'result.json',result)
        status('completed',**result)
    except BaseException:
        status('interrupted',error=traceback.format_exc())
        raise
    finally:
        from .c9_export import export
        export()
