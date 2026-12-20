"""C23 local full audit, portable tables and review archive."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile
from statistics import mean

from . import control as ctl
from .control import ROOT,OUT,KIT,read,write,sha,require,CFG
from .jobs import path,validate,get,task,native_spec
from .logic import family, fingerprint, opening, digest, order
from .match import schedule

DEST=OUT/'review'
SRC=Path(__file__).parent
PAIRS=CFG['must_play']+CFG['secondary']


def packmoves(ms):
    return ''.join(chr(v+33) for m in ms for v in m)


def line(h,x):
    print(json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False),file=h)


def quant(vs,p):
    x=(len(vs)-1)*p
    i=int(x)
    return vs[i]+(x-i)*(vs[min(i+1,len(vs)-1)]-vs[i])


def interval(values):
    rng=random.Random(230023)
    boot=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(10000))
    return [quant(boot,p) for p in (.025,.975)]


def stats(rows):
    return dict(n=len(rows),quiet=mean(r['quiet'] for r in rows),q=mean(r['q'] for r in rows),
                z=Counter(str(r['z']) for r in rows),pieces=mean(r['pieces'] for r in rows),
                attack=sum(r['attack'] for r in rows),defense=sum(r['defense'] for r in rows),
                flags={k:sum(r['flags'][k] for r in rows) for k in rows[0]['flags']})


def collection(book):
    write(DEST/'openings.json',{s:[[r['seed'],packmoves(r['moves'])] for r in seq] for s,seq in book.items()})
    write(DEST/'opening-exclusions.json',get(OUT/'queues.gz')['rejected'])
    with (DEST/'pilot.jsonl').open('w') as h:
        for r in book['pilot'][:32]:
            x=get(path(task(r,'pilot',8192,ctl.PROTOCOL)))
            if not x['reject']:
                line(h,packmoves(x['moves']))
    ledger=get(OUT/'ledger.gz')
    write(DEST/'admission.json',ledger)
    positions=0
    triggers=0
    with (DEST/'collection.jsonl').open('w') as h:
        for r in ledger:
            p=OUT/'raw'/r['split']/(r['key']+'.json.gz')
            require(sha(p)==r['sha'],'raw collection')
            x=get(p)
            require(x['freeze']==sha(OUT/'freeze.json'),'freeze')
            positions+=len(x['turns'])
            triggers+=sum(t['den'] for t in x['turns'])
            line(h,dict(family=x['family'],moves=packmoves(x['moves']),end=x['end'],nodes=x['nodes'],
                 reject=x['reject'],admission=r['reason'],
                 turns=[[t[k] for k in ('move','side','v','kind','depth','nodes')] for t in x['turns']]))
    indices=read(OUT/'indices.json')
    info={}
    for k in ('all','quiet_preferred','dev'):
        require(sha(OUT/(k+'.gz'))==indices[k],'index')
        rows=get(OUT/(k+'.gz'))
        info[k]=stats(rows)
        with (DEST/(k+'.jsonl')).open('w') as h:
            for r in rows:
                line(h,[r[v] for v in ('family','slot','ply','id','q','z','quiet')])
    replacements=get(OUT/'replacements.gz')
    with (DEST/'changes.jsonl').open('w') as h:
        for r in replacements:
            line(h,[r['original']['family'],r['slot'],r['original']['ply'],r['replacement']['ply'],
                    [k for k,v in r['original']['flags'].items() if v]])
    roots=get(OUT/'roots.gz')
    info.update(replacements=len(replacements),attempts=len(ledger),games=sum(bool(r['result']) for r in ledger),
                reasons=Counter(r['reason'] for r in ledger),den_triggers=triggers,positions=positions,
                eligible=stats(roots),accepted=Counter(r['split'] for r in ledger if r['reason']=='accepted'),
                draws=sum(r['result']['winner']==0 for r in ledger if r['reason']=='accepted'),
                duplicate=sum(r['excluded'].get('repeat',0)+r['excluded'].get('prior_family',0) for r in ledger),
                roots_per_1000s=1000*len(roots)/indices['seconds'])
    write(DEST/'data.json',info)
    return {r['key'] for r in roots}


def analyze(rows,ids,pairs,tier):
    vs={(r['pair'],r['family'],r['seed'],r['side']):r['result'] for r in rows}
    require(len(vs)==len(rows)==len(ids)*4*len(pairs),'schedule')
    result={}
    val={'W':1,'D':.5,'L':0}
    for pair in pairs:
        outcome=[r['result'] for r in rows if r['pair']==pair]
        means=[mean(val[vs[pair,k,s,c]] for s in CFG['seeds'] for c in (-1,1)) for k in ids]
        result[pair]=dict(pair=pair,families=len(ids),games=len(outcome),
            W_D_L=[outcome.count(x) for x in 'WDL'],score=mean(means),ci95=interval(means),
            per_seed={s:mean(val[vs[pair,k,s,c]] for k in ids for c in (-1,1)) for s in CFG['seeds']})
    write(DEST/(tier+'-scores.json'),result)
    matrix=Counter({a+b:0 for a in 'WDL' for b in 'WDL'})
    diffs=[]
    for k in ids:
        ds=[]
        for s in CFG['seeds']:
            for c in [-1,1]:
                a,b=[vs[t,k,s,c] for t in ('R3-H0','R4-H0')]
                matrix[a+b]+=1
                ds.append(val[b]-val[a])
        diffs.append(mean(ds))
    rates=[(y-x)/(len(ids)*4) for x,y in zip(result['R3-H0']['W_D_L'],result['R4-H0']['W_D_L'])]
    write(DEST/(tier+'-comparison.json'),dict(matrix=matrix,delta=mean(diffs),ci95=interval(diffs),WDL_delta=rates))


def tournament(book,freeze,seen):
    meta=read(OUT/'matches.json')
    tag=sha(OUT/'freeze.json')
    profile=freeze['profile']
    for tier in ['main','standard']:
        if tier=='standard' and not meta['gate']['run']:
            continue
        groups=[('standard' if tier=='standard' else 'must',CFG['must_play'])]
        if tier=='main' and profile['id']!='S-core':
            groups.append(('secondary',CFG['secondary']))
        openings=book[tier][:profile['match'] if tier=='main' else 64]
        ids=[r['id'] for r in openings]
        write(DEST/(tier+'_families.txt'),''.join(k+'\n' for k in ids))
        rows=[]
        hits=0
        count=0
        collisions=0
        with (DEST/(tier+'.jsonl')).open('w') as h:
            for label,pairs in groups:
                for i,jobs in enumerate(schedule(openings,pairs,tier,tag)):
                    block=read(OUT/'blocks'/f'{label}-{i:02}.json')
                    require(block['jobs']==[j['key'] for j in jobs],'plan')
                    for j,checksum in zip(jobs,block['hashes'],strict=True):
                        require(sha(path(j))==checksum,'game checksum')
                        x=get(path(j))
                        require(x['turns'][0]['side']==1 and len(x['turns'])+16==len(x['moves']) and
                                all(t['move']==m and t['side']==1-2*(j%2) and t['nodes']<=x['nodes']
                                    for j,(t,m) in enumerate(zip(x['turns'],x['moves'][16:]))),'decision audit')
                        g=validate(j,x)
                        n=sum(family(p) in seen for p in g.positions[17:-1])
                        hits+=n
                        count+=max(0,len(g.positions)-18)
                        collisions+=int(n>0)
                        r={k:x[k] for k in ('pair','seed','family','side','result')}
                        rows.append(r)
                        line(h,dict(**r,nodes=x['nodes'],end=x['end'],moves=packmoves(x['moves']),collisions=n))
                    ctl.tick(f'独立核验 {label} 批次 {i+1}')
        with (DEST/(tier+'.csv')).open('w',newline='') as h:
            w=csv.DictWriter(h,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        write(DEST/(tier+'-overlap.json'),dict(games=collisions,positions=hits,denominator=count))
        analyze(rows,ids,[p for _,pairs in groups for p in pairs],tier)


def report():
    info=read(DEST/'data.json')
    scores=read(DEST/'main-scores.json')
    comp=read(DEST/'main-comparison.json')
    freeze=read(OUT/'freeze.json')
    profile=freeze['profile']
    lift=info['quiet_preferred']['quiet']-info['all']['quiet']
    d=scores['R4-R3']
    a=scores['R4-H0']
    b=scores['R3-H0']
    w,_,l=[u-v for u,v in zip(a['W_D_L'],b['W_D_L'])]
    win=d['score']>=.52 and d['ci95'][0]>.5 and min(d['per_seed'].values())>.5 and a['score']>=.5 and comp['WDL_delta'][2]<=.02 and lift>=.1
    decision='值得独立确认' if win else ('明显不利' if d['ci95'][1]<.5 else '未定')
    n=profile['train']
    seeds=list(d['per_seed'].values())
    direction='同向' if (seeds[0]-.5)*(seeds[1]-.5)>0 else '未同时朝同一方向偏离 50%'
    def rate(x):
        return f"{x['score']:.2%}（95% 区间 {x['ci95'][0]:.2%} 至 {x['ci95'][1]:.2%}）"
    def table(s):
        return ['| 对阵 | 胜/和/负 | 胜率 | 得分率及按族区间 | 2321 / 2322 |','|---|---|---:|---|---|']+[
            f"| {k} | {'/'.join(map(str,x['W_D_L']))} | {x['W_D_L'][0]/x['games']:.2%} | {rate(x)} | "+
            ' / '.join(f'{v:.2%}' for v in x['per_seed'].values())+' |' for k,x in s.items()]
    text=['# C23 自主对弈续训结果','','2026-12-20 启动，C23-v1 '+profile['id']+' 档。','',
        f"新采 {info['games']} 盘，来自 {info['games']} 族，通过训练 {n} 族、开发 {profile['dev']} 族，合计 {info['eligible']['n']} 个去重根。两组相差 {info['replacements']} 个槽位。8 份末点各更新 {n} 次。R4 对 R3 得分 {rate(d)}，两种子{direction}。相对 R3，R4 对 H0 胜局变化 {w:+d}，负局变化 {l:+d}。主三项已完成。判定为**{decision}**。",'',
        f"安静占比 {info['all']['quiet']:.2%} → {info['quiet_preferred']['quiet']:.2%}，相差 {100*lift:.2f} 个百分点。"+
        ('干预较弱。' if lift<.1 else '')+f"共用 {profile['match']} 个独立评测族，每族四盘等权，置信区间只反映开局差异。",'',
        *table(scores),'',f"对 H0 的逐盘配对得分差为 {comp['delta']:+.2%}，区间 {comp['ci95'][0]:+.2%} 至 {comp['ci95'][1]:+.2%}。胜、和、负率差分别为 "+
        '、'.join(f'{x:+.2%}' for x in comp['WDL_delta'])+'。R1、R2 未直接交手。']
    if (DEST/'standard-scores.json').exists():
        text+=['','## 独立高节点验证','',*table(read(DEST/'standard-scores.json'))]
    else:
        text+=['','未执行条件高节点赛，见 standard-gate.json。']
    text+=['','## 解释与建议','',
        'H0 继承历史监督知识。本轮只检验一代继续训练。配对差异没有达到门槛时不能推断等价。开发和比赛数据不得进入下一代训练。',
        '下一轮建议使用全新独立族确认本次筛查信号。' if win else
        ('下一轮建议优先核查两种续训方案相对 H0 的退化。' if min(a['score'],b['score'])<.5 else
        '下一轮建议优先独立复验自主续训相对 H0 的收益。'),'','正式 H0 保持原状。']
    write(DEST/'results.md','\n'.join(text)+'\n')


def package():
    for name in ('STATE.json','NEXT.md'):
        shutil.copy(OUT/name,DEST/name)
    write(DEST/'checksums.sha256',''.join(sha(p)+'  '+str(p.relative_to(DEST))+'\n'
          for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='checksums.sha256'))
    path=OUT/'C23-review-compact-20261220.zip'
    tmp=path.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(DEST.rglob('*')):
            if p.is_file():
                z.write(p,p.relative_to(DEST))
    with tempfile.TemporaryDirectory(dir=OUT) as d,zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None,'CRC')
        z.extractall(d)
        result=json.loads(subprocess.check_output([sys.executable,'-B','-I','-c',
            'import sys,runpy;sys.path.insert(0,".");runpy.run_path("verify.py",run_name="__main__")'],cwd=d))
        write(OUT/'verified.json',result)
    tmp.replace(path)
    write(OUT/'archive.json',dict(name=path.name,size=path.stat().st_size,sha256=sha(path)))


def deliver():
    DEST.mkdir(exist_ok=True)
    freeze=read(OUT/'freeze.json')
    require(native_spec()==read(OUT/'manifest.json')['binding']['spec'],'H0 changed')
    for name in ('RUN.md','README.md','audit-search.md','deferred.md'):
        shutil.copy(ROOT/'docs/experiments/rl-c23'/name,DEST/name)
    for name in ('protocol.json','paired_score.py'):
        shutil.copy(KIT/name,DEST/name)
    for name in ('freeze.json','manifest.json','preflight.json','dev-H0.json','indices.json','standard-gate.json',
                 'history.json','historical-hits.json','models.json','matches.json','pilot.json','changes.patch'):
        shutil.copy(OUT/name,DEST/name)
    shutil.copy(SRC/'verify.py',DEST/'verify.py')
    shutil.copy(ROOT/'scripts/c23.sh',DEST/'c23.sh')
    for name in ['captures.py','engine/game.py','engine/rules.py']+['c23/'+p.name for p in SRC.glob('*.py')]:
        p=DEST/'jungle_nnue'/name
        p.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy(SRC.parent/name,p)
        (p.parent/'__init__.py').touch()
    (DEST/'jungle_nnue/__init__.py').touch()
    for folder in sorted((OUT/'fit').iterdir()):
        dest=DEST/'fit'/folder.name
        dest.mkdir(exist_ok=True,parents=True)
        for name in ('curve.csv','config.json','result.json'):
            shutil.copy(folder/name,dest/name)
    book=get(OUT/'queues.gz')['queues']
    seen=collection(book)
    tournament(book,freeze,seen)
    report()
    ctl.tick('在空目录复算抽样、损失与逐盘配对区间',DEST/'results.md')
    package()
    shutil.copy(DEST/'results.md',OUT/'results.md')
    ctl.tick('已完成，保留冻结 H0',OUT/'archive.json',status='COMPLETE',pending_job=None)
