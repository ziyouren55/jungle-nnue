"""C8 matched development, reserve-first branching, and independent confirmation."""
import subprocess
import time

from .c3_rollouts import bound, read, rules_families
from .c3_training import read_jsonl
from .c6_evaluation import protection
from .c6_pipeline import wait_receipt
from .c7_pipeline import matches
from .c8_rollouts import candidates, collect
from .c8_training import label_pack, organize, train
from .engine.rules import Position
from .engine.verification import replay
from .restart_matches import _binding, _family, _write, make_openings

MC = ('MC1','MC4','MC8')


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


def open_families(root,frozen):
    result = set()
    for ref in frozen['opening_sets'].values():
        for item in read(_binding(root,ref))['games']:
            result.update(rules_families(replay(item['log'])))
    return result


def scoped(root,base,frozen,family_sets,name):
    path = base/'protocol'/f'active-train-families-{name}.json'
    ancestors = set(read(_binding(root,frozen['training_families'])))
    _write(path, sorted(ancestors.union(*family_sets)))
    return {**frozen,'training_families':bound(root,path)}


def screen(root,base,cfg,run,frozen,phase,trained):
    players = {'H0':frozen['model'],**trained['players']}
    return matches(root,base,cfg,run,frozen,phase,players,seconds=3000,tactical=True)


def candidates_from(report, names, *, direct=False):
    if not report['passed']:
        return []
    selected = []
    for name in names:
        step = name.rsplit('-',1)[1]
        teacher = f'S-C8-{step}'
        paired = report['comparisons']
        a,b = paired[f'{name}-H0']['difference'],paired[f'{name}-{teacher}']['difference']
        guard = report['tactics']['guards'][name]
        qualified = a>=.05 and b>=0
        if direct:
            vs_h = report['pairings'][f'{name}/H0']['score_fraction']
            vs_s = report['pairings'][f'{name}/{teacher}']['score_fraction']
            qualified |= vs_h>=.55 and vs_s>=.52 and min(a,b)>=-.05
        if guard and qualified:
            selected.append((name,a,b))
    return [name for name,*_ in sorted(selected,key=lambda x:(-x[1],-x[2],int(x[0].rsplit('-',1)[1]),x[0]))]


def confirmation(root,base,cfg,run,frozen,models,name,stage):
    ctl = f"S-C8-{name.rsplit('-',1)[1]}"
    roster = {'H0':frozen['model'],name:models[name],ctl:models[ctl]}
    result = matches(root,base,cfg,run,frozen,stage,roster,((name,'H0'),(name,ctl)),seconds=4700,tactical=True)
    if not result['passed']:
        return {'complete':False,'gate_passed':False,'status':result.get('status','incomplete'),'name':name}
    direct = [result['pairings'][f'{name}/{opponent}'] for opponent in ('H0',ctl)]
    a = result['comparisons'][f'{name}-H0']
    b = result['comparisons'][f'{name}-{ctl}']
    accepted = (all(t['score_fraction']>=.55 and t['opening_bootstrap_95'][0]>.5 for t in direct)
                and a['difference']>=.05 and a['opening_bootstrap_95'][0]>0
                and b['difference']>=0 and result['tactics']['guards'][name])
    return {'complete':True,'gate_passed':accepted,'name':name,
            'result':bound(root,base/'evaluation'/stage/'result.json')}


def behavior(root,base,cfg,run,config,frozen,train_rows,dev,main,held_families):
    limit = run['deadline']-cfg['reserve_seconds']
    if time.time()+480>=limit:
        return {'status':'high_probe_complete_only','pilot':bound(root,base/'rollouts/probe-high-index.jsonl')}
    # Select from the original common roots only, and keep every tested policy on the same root plan.
    high_roots = train_rows[:64]
    model = frozen['model']
    folder = base/'rollouts'
    mini_path = folder/'behavior-pilot.json'
    if mini_path.is_file():
        pilot = read(mini_path)
    else:
        pilot = collect(root,base,cfg,model,'behavior-pilot',[('high',high_roots[:16],2)],
                        min(limit-300,time.time()+1500))
        _write(mini_path,pilot)
    if pilot['completed']!=pilot['expected']:
        return {'status':'high_probe_and_partial_pilot','pilot':pilot}
    available = limit-time.time()
    rate = max(pilot['worker_seconds']/pilot['workers'],pilot['wall_seconds'])/pilot['completed']
    design_path = folder/'behavior-design.json'
    if design_path.is_file():
        design = read(design_path)
    else:
        viable = [(n,k) for n,k in ((64,4),(32,4),(64,2),(32,2))
                  if available>max(0,n*k-32)*rate*1.25+2400]
        design = {'roots':viable[0][0],'K':viable[0][1]} if viable else {'roots':16,'K':2}
        _write(design_path,design)
    n,k = design['roots'],design['K']
    result = pilot if n==16 else collect(root,base,cfg,model,'behavior',
                [('high',high_roots[:n],k)],min(limit-1800,time.time()+4200))
    new_index = organize(root,(main['index'],result['index']))
    paired = []
    high_families = set()
    for row in high_roots[:n]:
        entries = new_index['high',row['id']]
        if [r['replicate_id'] for r in entries] != list(range(k)):
            continue
        families = set().union(*(read(_binding(root,ref))['families'] for ref in entries))
        if families & held_families:
            continue
        paired.append(row)
        high_families.update(families)
    outcome = {'status':'label_probe_only','pilot':pilot,'collection':result,'roots_paired':len(paired),'K':k}
    if len(paired)<max(32,n*.95) or time.time()+2000>=limit:
        return outcome
    arms = {'MC-L':('common','low',k),'MC-H':('common','high',k)}
    trained = train(root,base,cfg,run,config,phase='behavior',arms=arms,pools={'common':paired},dev=dev,
                    index=new_index,seed=cfg['seed'],goal=32,cap=16,batch_size=8)
    scoped_inputs = scoped(root,base,frozen,[high_families],'behavior')
    games = screen(root,base,cfg,run,scoped_inputs,'behavior',trained)
    return {**outcome,'status':'complete' if games['passed'] else 'evaluation_partial','training':trained}


def coverage(root,base,cfg,run,config,frozen,pool,train_rows,dev,main,held_families):
    cutoff = run['deadline']-cfg['reserve_seconds']
    if cutoff-time.time()<3400 or len(train_rows)<64:
        return {'status':'not_run_budget_or_supply'}
    repeated = train_rows[:64]
    used = {row['id'] for row in train_rows}
    # Existing C8 first replicates share the policy and seed contract. Add new roots to reach 256.
    wide = repeated+[row for row in train_rows if row not in repeated]
    wide = (wide+[row for row in pool['train'] if row['id'] not in used])[:256]
    novel = [row for row in wide if row['id'] not in used]
    if len(wide)<256:
        return {'status':'not_run_supply'}
    report = collect(root,base,cfg,frozen['model'],'wide',[('low',novel,1)],cutoff-2100)
    index = organize(root,(main['index'],report['index']))
    usable, families = [],set()
    for row in wide:
        entries = index['low',row['id']][:1]
        if not entries:
            continue
        visits = set(read(_binding(root,entries[0]))['families'])
        if visits & held_families:
            continue
        usable.append(row)
        families.update(visits)
    cost_repeat = sum(ref['actual_nodes_total'] for r in repeated for ref in index['low',r['id']][:4])
    cost_wide = sum(index['low',r['id']][0]['actual_nodes_total'] for r in usable)
    outcome = {'status':'partial','wide_roots':len(usable),'rep4_nodes':cost_repeat,
               'wide1_nodes':cost_wide,'rollouts':report}
    if len(usable)<256 or cutoff-time.time()<1900:
        return outcome
    arms = {'Repeat4':('repeat','low',4),'Wide1':('wide','low',1)}
    trained = train(root,base,cfg,run,config,phase='coverage',arms=arms,pools={'repeat':repeated,'wide':usable},
                    dev=dev,index=index,seed=cfg['seed'],goal=64,cap=16)
    games = screen(root,base,cfg,run,scoped(root,base,frozen,[families],'coverage'),'coverage',trained)
    return {**outcome,'status':'complete' if games['passed'] else 'evaluation_partial','training':trained,
            'node_cost_ratio_wide_vs_repeat':cost_wide/cost_repeat,
            'cost_matched_within_15_percent':abs(cost_wide/cost_repeat-1)<=.15}


def suite(root,base,cfg,run,config):
    status_path = base/'status.json'
    state = {'phase':'binding_inputs','passed':False,'champion':'H0'}
    _write(status_path,state)
    def advance(phase,**facts):
        state.update({'phase':phase,**facts})
        _write(status_path,state)
        print('C8 phase',phase,flush=True)
    frozen = freeze(root,base,cfg)
    opens = open_families(root,frozen)
    advance('waiting_for_collection')
    main = wait_receipt(base,'rollouts/main.json','collection.log',run['deadline']-cfg['reserve_seconds'])
    pool,_ = candidates(root,base,cfg)
    counts = main['design']
    rows = pool['train'][:counts['train_roots']]+pool['dev'][:counts['dev_roots']]
    train_rows,dev,index,split = label_pack(root,base,rows,(main['index'],),8,opens)
    if not train_rows or not dev or min(len(train_rows)/counts['train_roots'],len(dev)/counts['dev_roots'])<.95:
        advance('partial_overlap_or_missing',train_roots=len(train_rows),dev_roots=len(dev))
        _write(base/'result.json',state)
        return state
    holdout = opens | set().union(*(read(_binding(root,r))['families'] for row in dev for r in index['low',row['id']]))
    active = scoped(root,base,frozen,[set(split['training_families'])],'main')
    advance('training',train_roots=len(train_rows),dev_roots=len(dev),
            collection=bound(root,base/'rollouts/main.json'),split=bound(root,base/'data/split.json'))
    arms = {f'MC{k}':('main','low',k) for k in (1,4,8)}
    common = {'arms':arms,'pools':{'main':train_rows},'dev':dev,'index':index,'goal':128,
              'cap':2048//counts['train_roots']}
    trained = train(root,base,cfg,run,config,phase='main',seed=cfg['seed'],**common)
    advance('development',training=bound(root,base/'training/main/result.json'))
    result = screen(root,base,cfg,run,active,'development',trained)
    if not result['passed']:
        advance('partial_development',detail=result.get('status','verification_failed'))
        _write(base/'result.json',state)
        return state
    state['development'] = bound(root,base/'evaluation/development/result.json')
    contenders = [name for name in trained['players'] if name.split('-')[0] in MC]
    eligible = candidates_from(result,contenders)
    # Independent developer openings can support the second prespecified, direct-entry gate.
    reserve = cfg['reserve_seconds']
    if time.time()+reserve+3200<run['deadline']:
        paired = result['comparisons']
        fallback = [name for name in contenders if result['tactics']['guards'][name]
                    and paired[f'{name}-H0']['difference']>=-.05
                    and paired[f"{name}-S-C8-{name.rsplit('-',1)[1]}"]['difference']>=-.05]
        top = eligible or sorted(fallback,key=lambda name:(-paired[f'{name}-H0']['difference'],name))
        if top:
            name = top[0]
            ctl=f"S-C8-{name.rsplit('-',1)[1]}"
            roster = {'H0':active['model'],name:trained['players'][name],ctl:trained['players'][ctl]}
            advance('followup_development')
            check = matches(root,base,cfg,run,active,'followup_development',roster,((name,'H0'),(name,ctl)),
                            seconds=2600,tactical=True)
            state['followup_development'] = check.get('passed',False)
            if not eligible:
                eligible = candidates_from(check,[name],direct=True)
    state['qualified'] = eligible[:2]
    if eligible:
        advance('confirmation')
        chosen = eligible[0]
        confirmed = confirmation(root,base,cfg,run,active,trained['players'],chosen,'confirmation')
        state['confirmation'] = confirmed
        if confirmed['gate_passed'] and time.time()+5200<run['deadline']:
            advance('second_seed')
            label,point = chosen.rsplit('-',1)
            second = train(root,base,cfg,run,config,phase='second-seed',seed=cfg['second_seed'],
                           **{**common,'goal':int(point)},only=(label,'S-C8'),deadline=run['deadline']-4900)
            state['second_confirmation'] = confirmation(root,base,cfg,run,active,second['players'],chosen,'second_confirmation')
    advance('high_behavior')
    state['behavior'] = behavior(root,base,cfg,run,config,active,train_rows,dev,main,holdout)
    advance('coverage')
    state['coverage'] = coverage(root,base,cfg,run,config,active,pool,train_rows,dev,main,holdout)
    advance('complete',passed=True)
    _write(base/'result.json',state)
    return state
