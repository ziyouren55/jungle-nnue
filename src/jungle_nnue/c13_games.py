"""Isolated opening families, colour-swapped matches and frozen C13 tests."""
import csv
import hashlib
import os
import shutil
import time
import zipfile
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait
from .c13_pipeline import (ROOT,BASE,SOURCE,CFG,CONFIG,C12,PARENT,C6,PREV,NAMES,P,D,T,EV,STOP,M,SEED,
                           DEADLINE,guard,progress,read,bound,_binding,_write,immutable,phase_schedule)
from .c3_rollouts import (make_openings,evaluators,audit_record,play_record,rules_families,replay)
from .c3_expansion import evaluation_inventory
from .c11_prepare import native_binding,tactics
from .c11_matches import check_record,table
from .c11_stats import analyze,estimate
from .c12_pipeline import families


def protection():
    protected=set(read(_binding(ROOT,read(SOURCE/'split.done.json')['families'])))
    protected.update(read(C12/'protocol/training-families.json'))
    for ref in read(C12/'P3.done.json')['pools'].values():
        from .c3_training import read_jsonl
        protected.update(x['family'] for x in read_jsonl(_binding(ROOT,ref)))
    return protected


def add_games(blocked,refs):
    with ProcessPoolExecutor(max_workers=8) as pool:
        for start in range(0,len(refs),128):
            guard()
            for group in pool.map(families,refs[start:start+128],chunksize=8):
                blocked.update(group)
            progress(audited=min(start+128,len(refs)),expected=len(refs))


def history(players):
    native_binding(ROOT,PARENT)
    immutable(P/'roster.json',players)
    immutable(P/'config.json',CFG)
    immutable(P/'pairs.json',{s:phase_schedule(s) for s in ('A','B')})
    shutil.copyfile(ROOT/'docs/experiments/rl-c13/plan.md',P/'plan.md')
    blocked=protection()
    blocked.update(read(_binding(ROOT,read(C12/'history.done.json')['blocked'])))
    for k in ('P0','P3','P5','P1'):
        for x in read(_binding(ROOT,read(C12/'protocol'/(k+'.sha.json'))))['games']:
            blocked.update(rules_families(replay(x['log'])))
    refs=[r for path in sorted((C12/'evaluation').glob('*/*/receipt.json')) for r in read(path)['games']]
    assert len(refs)==4768
    add_games(blocked,refs)
    _write(P/'blocked.json',sorted(blocked))
    return dict(blocked=bound(ROOT,P/'blocked.json'),games=len(refs))


def openings(stage):
    path=P/(stage+'.json')
    seal=path.with_suffix('.sha.json')
    if seal.exists():
        return read(_binding(ROOT,read(seal)))['games']
    blocked=set(read(_binding(ROOT,read(SOURCE/'openings.done.json')['blocked'])))
    for prior in ('probe','A','B'):
        if prior==stage:
            break
        for x in read(_binding(ROOT,read(SOURCE/'protocol'/(prior+'.sha.json'))))['games']:
            blocked.update(rules_families(replay(x['log'])))
        refs=[r for p in sorted((SOURCE/'evaluation'/prior).glob('*/receipt.json')) for r in read(p)['games']]
        add_games(blocked,refs)
    n={'probe':4,'A':56,'B':120,'C':64}[stage]
    guard()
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
            progress(batch=name,saved=saved,expected=len(tasks),lanes=len(jobs),
                     stage_saved=sum(len(read(p)['games']) for p in folder.parent.glob('*/receipt.json'))+saved,
                     stage_target={'probe':32,'A':1600,'B':2880,'C':1920}[group])
    guard()
    games=[found[t['id']] for t in tasks]
    _write(rec,dict(games=games,seconds_this_attempt=time.time()-started))
    print('verified',group,name,len(games),flush=True)
    return games



def evaluation(stage,players):
    native_binding(ROOT,PARENT)
    n={'probe':4,'A':32,'B':96,'C':64}[stage]
    opens=openings(stage)
    trained=protection()
    if stage=='probe':
        groups=[[('H0','M1'),('M2-RL','M2-Control'),('H0',M),('M1',M)]]
    else:
        pairs=CFG['pairs'] if stage=='C' else phase_schedule(stage)
        groups=[pairs[i:i+6] for i in range(0,len(pairs),6)]
    out=[]
    rejected=set()
    for i in range(1 if stage in ('probe','C') else 25):
        subset=opens[:n] if not i else [opens[n+i-1]]
        for j,group in enumerate(groups):
            tasks=evaluation_inventory(dict(nodes=960,opening_count=len(subset),
                                       native_opening_count=len(subset)),SEED,group)
            name=f'round-{i:02d}-part-{j}'
            for item in batch(stage,name,tasks,subset,players):
                guard()
                r=check_record(item,players,subset,name,stage,trained)
                for key in ('left','right'):
                    actor=r[key]
                    r['seed_'+key]=CFG['training'].get(stage) if actor.endswith(('-N','-O')) else {
                        'M1':1730,'M2-RL':1732,'M2-Control':1732}.get(actor,'')
                if stage=='C':
                    for key in ('left','right'):
                        r['seed_'+key]={'M1':1730,'M1-N':1734}.get(r[key],1735 if r[key] in CFG['mix'] else '')
                out.append(r)
                if r['overlap'] and stage!='probe':
                    rejected.add(r['opening_seed'])
        if i==len(rejected):
            break
    for r in out:
        r['included']=int(r['opening_seed'] not in rejected)
    folder=EV/stage
    table(folder/'games.csv',out)
    count=sum(r['included'] for r in out)
    if stage=='C':
        n-=len(rejected)
        assert n>0 and count==30*n
    else:
        assert count=={'probe':32,'A':1600,'B':2880,'C':1920}[stage]
    report=analyze(folder/'games.csv',SEED,opponent=M)
    report.update(valid=count,rejected=sorted(rejected))
    _write(folder/'summary.json',report)
    splits=[]
    for pair in report['pairs']:
        for color in ('black','white'):
            sample=[x for x in out if x['included'] and x['pairing']==pair and x['color_left']==color]
            assert len(sample)==n
            splits.append(dict(pair=pair,color=color,mean=sum(x['score_left'] for x in sample)/n,
                               reasons=str(Counter(x['terminal_reason'] for x in sample))))
    table(folder/'colour.csv',splits)
    table(folder/'paired.csv',[dict(pair=k,gap=x['mean'],low=x['ci95'][0],high=x['ci95'][1])
                               for k,x in report['paired'].items()])
    return report


def conditions(stage,r):
    pairs=r['pairs']
    if stage=='A':
        halt=all(pairs[k+'-N/'+k]['ci95'][1]<.5 for k in ('H0','M1'))
        if halt:
            _write(BASE/'halt.json',dict(reason='both new models clearly regressed'))
        return dict(valid=r['valid'],regression=halt)
    tests={}
    ix=np.random.default_rng(SEED).integers(96,size=(20000,96))
    for group in ('pairs','paired'):
        v=r[group]
        x=np.array(v['M1-N/M1-O']['by_family'])-np.array(v['H0-N/H0-O']['by_family'])
        tests[group]=estimate(x,ix)
    checks=dict(primary=pairs['M1-N/M1-O']['ci95'][0]>.5,
                baseline=pairs['M1-N/M1']['ci95'][0]>.5,
                external=r['paired']['M1-N/M1']['ci95'][0]>-.05,
                tactics=read(BASE/'tacticsB.done.json')['guards']['M1-N'])
    return dict(valid=r['valid'],main=pairs['M1-N/M1-O'],interaction=tests,
                checks=checks,review=all(checks.values()))


def archive():
    result={'official':'H0','stopped':(BASE/'halt.json').exists()}
    lines=['# C13 新旧教师池对照','正式模型保留 H0。每个配对按开局族平均两色。A 与 B 独立报告。']
    for stage in ('A','B'):
        if not (BASE/(stage+'.done.json')).exists():
            continue
        result[stage]=read(BASE/(stage+'.done.json'))
        d=EV/stage
        saved=read(d/'summary.json')
        assert all(saved[k]==v for k,v in analyze(d/'games.csv',SEED,opponent=M).items())
        lines.extend(['','## '+stage,'','|配对|胜和负|得分|95% 区间|','|---|---|---|---|'])
        for k,x in saved['pairs'].items():
            lines.append(f"|{k}|{x['wins']}/{x['draws']}/{x['losses']}|{x['mean']:.2%}|{x['ci95'][0]:.2%} 至 {x['ci95'][1]:.2%}|")
    if 'B' in result:
        b=result['B']
        lines.insert(2,'主检验 M1-N 对 M1-O '+('通过' if b['checks']['primary'] else '证据不足')+
                     '。复验条件 '+str(b['checks'])+'。相同样本更换顺序，尚需独立数据验证。')
    else:
        lines.insert(2,'A 触发停止条件，未执行 B。')
    _write(BASE/'result.json',result)
    (BASE/'C13-AI-brief.md').write_text('\n'.join(lines)+'\n')
    output=[]
    for lite in (True,False):
        path=BASE/('C13-AI-lite.zip' if lite else 'C13-full.zip')
        temp=path.with_suffix('.part')
        manifest=[]
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p in sorted(BASE.rglob('*')):
                guard()
                if p.is_symlink() or not p.is_file() or p.suffix not in ('.json','.md','.csv','.log','.jsonl'):
                    continue
                k=p.relative_to(BASE).as_posix()
                if k in ('progress.json','status.json','data/inventory.jsonl') or k.startswith('data/sealed'):
                    continue
                if lite and (k.count('/')>=3 and k.startswith('evaluation/') or k.startswith('data/')
                             or p.name in ('blocked.json','families.json','portable.json')):
                    continue
                raw=p.read_bytes()
                z.writestr(k,raw)
                manifest.append(hashlib.sha256(raw).hexdigest()+'  '+k)
            z.writestr('manifest.sha256','\n'.join(manifest)+'\n')
        with zipfile.ZipFile(temp) as z:
            assert z.testzip() is None
        temp.replace(path)
        output.append(dict(**bound(ROOT,path),size=path.stat().st_size))
    return dict(files=output)


def execute(stage,players):
    if stage=='openings':
        return history(players)
    if stage=='archive':
        return archive()
    if stage=='probe':
        import time
        start=time.monotonic()
        r=evaluation(stage,players)
        sec=(time.monotonic()-start)/32
        estimate=max(5.3,sec)*1.25*4480
        return dict(valid=r['valid'],seconds_each=sec,projected_seconds=estimate)
    tag=stage[-1]
    roster=read(BASE/('fit'+tag+'.done.json'))['roster']
    for ref in roster.values():
        _binding(ROOT,ref)
    if stage.startswith('tactics'):
        import torch
        torch.set_num_threads(1)
        return tactics(ROOT,T/('fit'+tag),PREV,C6,roster)
    if stage=='C':
        immutable(P/'config.json',CFG)
        immutable(P/'roster.json',roster)
        r=evaluation(stage,roster)
        lines=['# C13 C 知识保持与 Misty-T100','实验日期 2026-12-15','',
               f"有效对局 {r['valid']}，剔除开局族 {r['rejected']}。探索性结果，保留 H0。",'']
        for k,v in r['pairs'].items():
            lo,hi=v['ci95']
            lines.append(f"- {k} {v['wins']}胜 {v['draws']}和 {v['losses']}负，得分 {v['mean']:.2%}，95% 区间 {lo:.2%} 至 {hi:.2%}")
        for name in CFG['mix']:
            curve=read(T/'fitC'/name/'result.json')['curve']
            scores=curve[-1]['scores']
            lines.append(f"- {name} 教师 CE {scores['fresh']['ce']:.4f}，自主 CE {scores['autonomous']['ce']:.4f}")
        (BASE/'brief.md').write_text('\n'.join(lines)+'\n')
        return dict(valid=r['valid'],rejected=r['rejected'])
    return conditions(stage,evaluation(stage,roster))
