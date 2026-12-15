"""Frozen C12 workflow. Phase inputs and completed game records survive restart."""
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait
from .c12_control import ROOT, CONFIG, CFG, BASE, TEST
from .c11_prepare import (BASE as C11, OLD, PREV, C6, PARENT, read, bound, _write,
                          _binding, rows, native_binding, tactics, digest)
from .c11_matches import table, check_record
from .c11_stats import analyze
from .c3_rollouts import (make_openings, evaluators, audit_record, play_record,
                          _family, Position, rules_families, replay, write_rows)
from .c3_expansion import evaluation_inventory
from .c3_training import read_jsonl

STOP=BASE/'STOP'
M='Misty-D4'
RL,CONTROL,OLDARM,S='M2-RL','M2-Control','M2-Old','M2-S'
SEED=CFG['statistics']
DEADLINE=float(os.environ.get('C12_DEADLINE','inf'))
CP= C11/'training/fit-1730/G8-L/step-000512.pt'
P=BASE/'protocol'
D=BASE/'data'
EV=BASE/'evaluation'
T=BASE/'training'
PHASES={'P0':[('M1','H0'),('TD8','H0'),('M1','TD8'),('M1','S'),('TD8','S')],
        'P5':[(RL,x) for x in (CONTROL,'M1','H0',OLDARM,S)]+[(CONTROL,x) for x in ('M1','H0',OLDARM)],
        'P1':[('MC-H0','TD8'),('MC-H0','M1')]}
PHASES['P0'] += [(x,M) for x in ('H0','M1','TD8','S')]
PHASES['P5'] += [(x,M) for x in ('H0','M1',RL,CONTROL,OLDARM,S)]


def guard():
    if time.time()>=DEADLINE:
        STOP.touch()
    if STOP.exists():
        raise SystemExit(0)


def progress(**kw):
    _write(BASE/'progress.json',dict(stage=sys.argv[1],**kw))


def immutable(path,obj):
    if path.exists():
        if read(path)!=json.loads(json.dumps(obj)):
            raise ValueError('identity mismatch '+str(path))
    else:
        _write(path,obj)


def roster():
    ref=C11/'protocol/roster.json'
    assert bound(ROOT,ref)['sha256']==CFG['roster'] and bound(ROOT,CP)['sha256']==CFG['checkpoint']
    old=read(ref)
    assert old['H0']==PARENT['model'] and old['MC-1730']['sha256']==CFG['model']
    players={'H0':old['H0'],'M1':old['MC-1730'],'TD8':old['TD8-1730'],'S':old['S-1730'],**PARENT['opponents']}
    for item in players.values():
        _binding(ROOT,item)
    return players


def families(ref):
    return rules_families(replay(read(_binding(ROOT,ref))['log']))


def history():
    native_binding(ROOT,PARENT)
    players=roster()
    assert all(read(C11/'training/1730/guards.json')['guards'].values())
    for arm in ('MC','TD8','S'):
        assert max(read(C11/'training/1730'/arm/'inference-check.json')['maximum'])<1e-5
    immutable(P/'players.json',players)
    immutable(P/'pairs.json',PHASES)
    immutable(P/'config.json',CFG)
    shutil.copyfile(ROOT/'docs/experiments/rl-c12/plan.md',P/'plan.md')
    blocked=set(read(OLD/'protocol/excluded.json'))
    training=set(read(_binding(ROOT,read(OLD/'protocol/inputs.json')['training_families'])))
    for name in ('G8192','dev','heldout','C5-dev'):
        training.update(x['family'] for x in rows(name))
    blocked.update(training)
    refs=[]
    for prior in (OLD,C11):
        for file in (prior/'protocol').glob('opening-*.json'):
            for rec in read(file).get('games',[]):
                blocked.update(rules_families(replay(rec['log'])))
    for path in sorted((OLD/'evaluation').glob('*/result.json')):
        refs.extend(read(path)['games'])
    for path in sorted((C11/'evaluation').glob('*/games.csv')):
        with path.open() as stream:
            refs.extend(dict(path=r['trace_path'],sha256=r['trace_sha256']) for r in csv.DictReader(stream))
    assert len(refs)==5192
    with ProcessPoolExecutor(max_workers=8) as pool:
        for start in range(0,len(refs),256):
            guard()
            for group in pool.map(families,refs[start:start+256],chunksize=8):
                blocked.update(group)
            progress(audited=min(start+256,len(refs)),history=len(refs))
    _write(P/'historical.json',sorted(blocked))
    _write(P/'training-families.json',sorted(training))
    _write(P/'history-index.json',[dict(path=r['path'],sha256=r['sha256']) for r in refs])
    return dict(checked=len(refs),blocked=bound(ROOT,P/'historical.json'),
                training=bound(ROOT,P/'training-families.json'))


def previous(stage):
    ref=read(BASE/'history.done.json')
    blocked=set(read(_binding(ROOT,ref['blocked'])))
    for group in ['P0','P3','P5','P1']:
        if group==stage:
            break
        for g in read(P/(group+'.json'))['games']:
            blocked.update(rules_families(replay(g['log'])))
        for p in sorted((EV/group).glob('*/receipt.json')):
            for r in read(p)['games']:
                guard()
                blocked.update(families(r))
    return blocked


def openings(stage,n):
    path=P/(stage+'.json')
    seal=P/(stage+'.sha.json')
    if seal.exists():
        return read(_binding(ROOT,read(seal)))['games']
    blocked=previous(stage)
    obj=make_openings(dict(opening_seed=CFG['openingSeeds'][stage],opening_count=n,opening_plies=16),blocked)
    assert len(obj['games'])==n
    immutable(path,obj)
    immutable(seal,bound(ROOT,path))
    return obj['games']


def lane(folder,tasks,opens,players,cpu,deadline):
    os.sched_setaffinity(0,{cpu})
    models,portable=evaluators(ROOT,players)
    out=[]
    for t in tasks:
        if STOP.exists() or time.time()>=deadline:
            break
        file=folder/(t['id']+'.json')
        opening=opens[t['opening']]['log']
        if file.exists():
            game=read(file)
        else:
            game=play_record(ROOT,folder,t,opening,models,PARENT,deadline)
            if game['status']!='terminal':
                _write(file.with_suffix('.partial'),game)
                if not STOP.exists() and time.time()<deadline:
                    raise ValueError(game['status'])
                break
        audit_record_result,_=audit_record(game,t,opening,portable)
        assert game['status']=='terminal'
        if 'native_stderr' in game:
            assert not _binding(ROOT,game['native_stderr']).stat().st_size
        if not file.exists():
            _write(file,game)
        out.append(dict(**bound(ROOT,file),assignment=t,result=game['log']['result'],audit=audit_record_result))
    return out


def batch(group,name,tasks,opens,players):
    guard()
    folder=EV/group/name
    folder.mkdir(parents=True,exist_ok=True)
    assert len({t['id'] for t in tasks})==len(tasks)
    players={k:players[k] for k in sorted({x for t in tasks for x in t['players'] if x!=M})}
    for ref in players.values():
        _binding(ROOT,ref)
    immutable(folder/'schedule.json',dict(tasks=tasks,openings=opens,players=players))
    rec=folder/'receipt.json'
    if rec.exists():
        games=read(rec)['games']
        assert [r['assignment'] for r in games]==tasks
        for item in games:
            _binding(ROOT,item)
        return games
    flag=folder/'STOP'
    if not flag.is_symlink():
        flag.symlink_to(os.path.relpath(STOP,folder))
    cpus=CFG['workers'][:min(len(tasks),len(CFG['workers']))]
    print('batch',group,name,len(tasks),flush=True)
    found={}
    started=time.time()
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        jobs=[pool.submit(lane,folder,tasks[i::len(cpus)],opens,players,cpu,DEADLINE)
              for i,cpu in enumerate(cpus)]
        while jobs:
            done,jobs=wait(jobs,timeout=2)
            for j in done:
                for r in j.result():
                    found[r['assignment']['id']]=r
            saved=sum(1 for f in folder.glob('*.json') if f.name!='schedule.json')
            progress(batch=name,saved=saved,expected=len(tasks),lanes=len(jobs))
    guard()
    games=[found[t['id']] for t in tasks]
    _write(rec,dict(games=games,seconds_this_attempt=time.time()-started))
    print('verified',group,name,len(games),flush=True)
    return games


def evaluation(stage,players):
    native_binding(ROOT,PARENT)
    n=96 if stage=='P5' else 48
    opens=openings(stage,n+24)
    trained=set(read(_binding(ROOT,read(BASE/'history.done.json')['training'])))
    if stage!='P0':
        for key in (RL,CONTROL):
            trained.update(r['family'] for r in read_jsonl(_binding(ROOT,read(BASE/'P3.done.json')['pools'][key])))
    pairs=PHASES[stage]
    out=[]
    rejected=set()
    for i in range(25):
        subset=opens[:n] if not i else [opens[n+i-1]]
        tasks=evaluation_inventory(dict(nodes=960,opening_count=len(subset),native_opening_count=len(subset)),SEED,pairs)
        name='main' if not i else f'reserve-{i}'
        items=batch(stage,name,tasks,subset,players)
        for item in items:
            guard()
            r=check_record(item,players,subset,name,stage,trained)
            r['seed_left']=seed_for(r['left'])
            r['seed_right']=seed_for(r['right'])
            out.append(r)
            if r['overlap']:
                rejected.add(r['opening_seed'])
        if i==len(rejected):
            break
    for r in out:
        r['included']=int(r['opening_seed'] not in rejected)
    folder=EV/stage
    table(folder/'games.csv',out)
    count=sum(r['included'] for r in out)
    assert count==len(pairs)*2*n
    report=analyze(folder/'games.csv',SEED)
    report.update(valid=count,rejected=sorted(rejected))
    _write(folder/'summary.json',report)
    return report


def seed_for(name):
    if name in (M,'H0'):
        return ''
    return 1732 if name.startswith('M2-') else 1730

def rehearsal(stage,players):
    opens=make_openings(dict(opening_seed=73519171,opening_count=1,opening_plies=16))['games']
    tasks=evaluation_inventory(dict(nodes=128,opening_count=1,native_opening_count=1),SEED,[('M1','H0')])
    first=batch('check','first',tasks[:1],opens,players)
    if stage=='testA':
        return first[0]
    assert read(BASE/'testA.done.json')==first[0]
    second=batch('check','second',tasks[1:],opens,players)
    for item in first+second:
        check_record(item,players,opens,'verify','test',set())
    return dict(verified=2,reused=1)


def main(stage):
    started=time.monotonic()
    if not __debug__:
        raise ValueError('assertions required')
    for folder in (P,D,EV,T):
        folder.mkdir(parents=True,exist_ok=True)
    players=roster()
    if TEST:
        result=rehearsal(stage,players)
    elif stage=='history':
        result=history()
    elif stage=='P0':
        r=evaluation(stage,players)
        result=dict(valid=r['valid'],seconds=time.monotonic()-started,elapsed=read(BASE/'status.json')['used'],h0=r['pairs']['M1/H0']['ci95'],misty=r['paired']['M1/H0']['ci95'])
        if result['h0'][1]<.5 or result['misty'][1]<-.05:
            _write(BASE/'halt.json',dict(reason='P0_regression',**result))
    else:
        from .c12_later import execute
        result=execute(stage,players)
    guard()
    _write(BASE/(stage+'.done.json'),result)
    print('stage verified',stage,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
