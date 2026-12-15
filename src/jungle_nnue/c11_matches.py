"""Bounded schedules with one roster per stage and global family exclusions."""
import csv,time,os,traceback,subprocess
from collections import Counter
from .c11_prepare import (ROOT,CONFIG,CFG,BASE,P,D,T,OLD,PARENT,committed_config,read,_binding,_write,
                          bound,status,schedule,prepare,rules_families,replay,write_rows)
from .c11_stats import analyze,primary,decisions
from .c3_expansion import evaluation_inventory
from .c3_rollouts import run_schedule
from .c3a_e0 import score

EV=BASE/'evaluation'
AN=BASE/'analysis'

def table(path,rows):
    if not rows:return
    temp=path.with_suffix('.part')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)

def check_record(item,roster,opens,stage,group,trained):
    task=item['assignment']
    name,opp=task['pair']
    game=read(_binding(ROOT,item))
    opening=opens[task['opening']]
    states=replay(game['log'])
    assert game['log']['result']==item['result'] and game['status']=='terminal'
    assert game['log']['moves'][:16]==opening['log']['moves']
    point=score(item)
    return dict(stage=stage,opening_set=group,opening_family=opening['seed'],opening_seed=opening['seed'],
        color_left='white' if task['swap'] else 'black',pairing=name+'/'+opp,left=name,right=opp,
        left_sha=roster[name]['sha256'],right_sha=roster.get(opp,PARENT['native_binary'])['sha256'],
        seed_left=name.split('-')[-1] if name!='H0' else '',seed_right=opp.split('-')[-1] if opp not in ('H0','Misty-D4') else '',
        score_left=point,wdl={1:'W',.5:'D',0:'L'}[point],terminal_reason=item['result']['reason'],
        plies=item['audit']['moves'],configured_nodes=task['nodes'],actual_nodes=item['audit']['nodes'],
        wall_seconds=sum(r['search']['seconds'] for r in game['turns']),trace_path=item['path'],
        trace_sha256=item['sha256'],legal_replay_status='passed',overlap=bool(rules_families(states)&trained),included=1)

def phase(stage,group,pairs,opens,roster,trained,deadline):
    folder=EV/'jobs'/stage
    folder.mkdir(parents=True,exist_ok=True)
    result=folder/'verified.json'
    if result.exists():
        saved=read(result)
        assert saved['pairs']==[list(t) for t in pairs] and saved['seeds']==[o['seed'] for o in opens]
        for r in saved['rows']:_binding(ROOT,dict(path=r['trace_path'],sha256=r['trace_sha256']))
        return saved['rows']
    settings=dict(nodes=960,opening_count=len(opens),native_opening_count=len(opens))
    tasks=evaluation_inventory(settings,CFG['stats_seed'],pairs)
    actors={n:roster[n] for pair in pairs for n in pair if n!='Misty-D4'}
    status('games',stage_name=stage,expected=len(tasks),group=group)
    parent={**PARENT,'cpus':CFG['workers']}
    done={}
    for attempt in range(3):
        d=folder if not attempt else folder/f'retry-{attempt}'
        pending=[task for task in tasks if task['id'] not in done]
        if not pending:break
        budget=int(deadline-time.time())
        if budget<90:break
        if (d/'schedule.json').exists():budget=read(d/'schedule.json')['schedule']['seconds']
        receipt=run_schedule(ROOT,d,pending,opens,actors,parent,budget)
        _write(d/'receipt.json',receipt)
        for item in receipt['games']:
            key=item['assignment']['id']
            assert key not in done
            done[key]=item
    if len(done)!=len(tasks):raise RuntimeError((stage,'incomplete',len(done),len(tasks)))
    out=[check_record(done[t['id']],actors,opens,stage,group,trained) for t in tasks]
    _write(result,dict(pairs=pairs,seeds=[o['seed'] for o in opens],rows=out))
    print('verified',stage,len(out),flush=True)
    return out

def series(group,stages,roster,trained,deadline):
    o=read(_binding(ROOT,read(P/'openings.json')[group]))['games']
    n=4 if group=='probe' else 48
    d=EV/group
    d.mkdir(exist_ok=True,parents=True)
    out=[]
    for stage,matchups in stages.items():
        out+=phase(stage,group,matchups,o[:n],roster,trained,deadline)
    allpairs=[pair for terms in stages.values() for pair in terms]
    assert len(set(allpairs))==len(allpairs)
    rejected={r['opening_seed'] for r in out if r['overlap']}
    for j,opening in enumerate(o[n:]):
        if len(out)//(2*len(allpairs))-len(rejected)>=n:break
        extra=phase(group+'-reserve-'+str(j),group,allpairs,[opening],roster,trained,deadline)
        out+=extra
        rejected.update(r['opening_seed'] for r in extra if r['overlap'])
    for row in out:row['included']=int(row['opening_seed'] not in rejected)
    table(d/'games.csv',out)
    assert sum(r['included'] for r in out)==n*2*len(allpairs)
    assert len({(r['left_sha'],r['right_sha'],r['opening_seed'],r['color_left']) for r in out})==len(out)
    report=analyze(d/'games.csv',CFG['stats_seed'],CFG['draws'])
    report.update(rejected=sorted(rejected),valid_games=sum(r['included'] for r in out),total=len(out))
    _write(d/'summary.json',report)
    table(d/'paired.csv',[dict(contrast=k,mean=v['mean'],lo=v['ci95'][0],hi=v['ci95'][1]) for k,v in report['paired'].items()])
    return report

def execute():
    committed_config(ROOT,CONFIG)
    run=read(BASE/'run.json')
    until=run['deadline']-1500
    while not (P/'ready.json').exists():
        if read(BASE/'status.json')['stage']=='prepare_error':raise RuntimeError('prepare failed')
        if time.time()>=until:raise TimeoutError('preparation deadline')
        time.sleep(5)
    EV.mkdir(exist_ok=True)
    AN.mkdir(exist_ok=True)
    roster={}
    guards={}
    for seed in (1729,1730):
        roster.update(read(T/str(seed)/'roster.json'))
        guards.update(read(T/str(seed)/'guards.json')['guards'])
    assert len(roster)==7
    _write(P/'roster.json',roster)
    jobs=schedule()
    assert read(P/'schedules.json')=={k:[list(p) for p in v] for k,v in jobs.items()}
    _write(P/'frozen.json',dict(git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files=[bound(ROOT,x) for x in sorted(P.iterdir()) if x.is_file() and x.name!='frozen.json'],time=time.time()))
    trained=set(read(_binding(ROOT,read(P/'opening-audit.json')['training'])))
    series('probe',{'probe':jobs['probe']},roster,trained,until)
    start=time.time()
    report=series('E',{k:jobs[k] for k in ('old','new','external','extension','control')},roster,trained,until)
    tests=primary(report)
    verdict=decisions(report,tests,guards)
    _write(AN/'primary-tests.json',tests)
    _write(AN/'decision.json',verdict)
    _write(AN/'history-comparison.json',read(OLD/'evaluation/confirmation/result.json')['pairings'])
    table(AN/'seed-comparison.csv',[dict(test=h,seed=s,effect=e) for h,v in tests.items() for s,e in v['effects'].items()])
    per_game=max(3.,(time.time()-start)/1824)
    spare=until-time.time()
    unstable=any(t['unstable'] for t in tests.values())
    count=next((n for n in (864,480) if unstable and spare>=480+1.25*per_game*n),0)
    _write(P/'third-seed.json',dict(games=count,unstable=unstable,measured=per_game,remaining_before_archive=spare))
    _write(BASE/'result.json',dict(E=1824,core=1152,probe=16,decision=verdict,third_planned=count,third_completed=0))
    if count:
        for row in csv.DictReader((EV/'E/games.csv').open()):
            trained.update(rules_families(replay(read(ROOT/row['trace_path'])['log'])))
        third=prepare(1731,run)
        _write(P/'roster-F.json',third)
        series('F',{'F-direct':jobs['F'][:5],**({'F-external':jobs['F'][5:]} if count==864 else {})},third,trained,until)
        _write(BASE/'result.json',{**read(BASE/'result.json'),'third_completed':count})
    status('archiving')

if __name__=='__main__':
    import fcntl
    lock=(BASE/'matches.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (BASE/'archive.json').exists():raise SystemExit('already archived')
    try:
        execute()
    except BaseException:
        status('interrupted',error=traceback.format_exc())
        raise
    finally:
        if (BASE/'result.json').exists():
            from .c11_export import export
            export()
    status('completed',official='H0')
