"""J30 paired node diagnostic isolated from parent experiments."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from j28 import ctl

ROOT=ctl.ROOT
OUT=ctl.OUT=ROOT/'artifacts/runs/rl-j30-nodes/20261223-v1'
NIGHT=ROOT/'artifacts/runs/rl-j30-night/20261222-v1'
CYCLE=ROOT/'artifacts/runs/rl-j30-cycle/20261223-v1'
HERE=Path(__file__).resolve().parent
PLAN=ROOT/'docs/experiments/rl-j30-night/nodes-plan.md'
ctl.STATE,ctl.STOP=OUT/'STATE.json',OUT/'STOP'
ctl.CMD='bash scripts/j30_nodes/run.sh resume'
ctl.START=1797954451
LIMIT=1797981600-ctl.START
ctl.CFG=dict(ctl.CFG,id='J30-nodes',active_seconds=1797983700-ctl.START,
             deadline=1797983700,no_new_games_after=LIMIT)
ctl.PROTOCOL=ctl.sha(PLAN)
from jungle_nnue.c23 import jobs
from jungle_nnue.c23.control import require,read,write,sha,CFG
from jungle_nnue.c23.logic import fingerprint
from jungle_nnue.j28.common import lock,load
from jungle_nnue.j28.dispatch import matches,blocks
import nodes_verify as verify

D=OUT/'review'
PACK=OUT/'J30-nodes-review-compact.zip'


def plan(seconds):
    return min(96,int((seconds-180)//(7.3*4*16))*16)


def bind():
    require(OUT==jobs.OUT and OUT not in (NIGHT,CYCLE),'isolation')
    for run in (NIGHT,CYCLE):
        require(read(run/'STATE.json')['status']=='COMPLETE','prior incomplete')
        a=read(run/'archive.json')
        require(sha(run/a['name'])==a['sha256'],'archive')
    with zipfile.ZipFile(NIGHT/read(NIGHT/'archive.json')['name']) as z:
        for f in ['models.json','match-freeze.json','schedule.json','matches/main.jsonl']:
            require(z.read(f)==(NIGHT/'review'/f).read_bytes(),'binding')
    spec=read(NIGHT/'review/models.json')
    require(spec['library']==CFG['library'] and sha(ROOT/spec['library']['path'])==spec['library']['sha256'],'binary')
    for a in 'ER':
        for s in (2521,2522):
            label=f'{a}-{s}'
            folder=NIGHT/'fit'/label
            meta=read(folder/'result.json')
            require(spec['models'][label]==meta['ref'] and all(sha(ROOT/v['path'])==v['sha256']
                    for v in meta['ref'].values()),'model')
            require(all(sha(folder/'native'/k)==h for k,h in meta['hashes'].items()),'weights')
    for f,h in read(ROOT/'artifacts/runs/rl-j28/20261221-v1/manifest.json')['binding']['code'].items():
        require(sha(ROOT/f)==h,'engine')
    p=OUT/'budget.json'
    if not p.exists():
        t=LIMIT-ctl.elapsed()
        write(p,dict(seconds=t,n=plan(t)))
    budget=read(p)
    n=budget['n']
    require(n==plan(budget['seconds']),'budget')
    if n<32:
        return None
    rows=read(NIGHT/'review/schedule.json')['main']['rows'][:n]
    return lock(OUT/'freeze.json',dict(n=n,rows=rows,models=spec,budget=budget,
                night=read(NIGHT/'archive.json'),prior_tag=fingerprint(read(NIGHT/'review/match-freeze.json')),
                code={str(p.relative_to(ROOT)):sha(p) for p in (PLAN,HERE/'run.py',HERE/'run.sh',HERE/'nodes_verify.py')}))


def check(p):
    with tempfile.TemporaryDirectory(dir=OUT) as t,zipfile.ZipFile(p) as z:
        require(z.testzip() is None,'CRC')
        z.extractall(t)
        return json.loads(subprocess.check_output([sys.executable,'-B','-I','-c',
            'import sys,runpy;sys.path.insert(0,".");runpy.run_path("verify.py",run_name="__main__")'],cwd=t))


def review(seal):
    D.mkdir(exist_ok=True)
    shutil.copy(OUT/'freeze.json',D)
    with (NIGHT/'review/matches/main.jsonl').open() as f:
        prior={x['key']:x['sha'] for x in map(json.loads,f) if x['pair']=='E-R'}
    for src,tier,n,tag in [(NIGHT,'main',3072,seal['prior_tag']),(OUT,'standard',21194,fingerprint(seal))]:
        with (D/(tier+'.jsonl')).open('w') as f:
            for i,group in enumerate(blocks(tier,(seal['rows'],n,['E-R']),tag)):
                hashes=prior if src==NIGHT else dict(read(OUT/'blocks'/f'standard-{i:02}.json'))
                for j in group:
                    key=j['key']
                    path=src/'raw'/tier/(key+'.json.gz')
                    digest=hashes[key]
                    require(read(path.with_suffix('.receipt'))['sha']==digest,'receipt')
                    x=load(path,digest)
                    g=jobs.validate(j,x)
                    require(len(g.moves)==16+len(x['turns']),'count')
                    for idx,t in enumerate(x['turns'],16):
                        require(t['side']==g.positions[idx].side and t['move']==x['moves'][idx]==t['pv'][0],'turn')
                    row={k:x[k] for k in ('family','pair','side','seed','result','nodes','key','end')}
                    print(json.dumps(dict(**row,sha=digest,usage=[[t['nodes'],t['depth']] for t in x['turns']],
                          moves=''.join(chr(i+33) for xy in x['moves'] for i in xy)),separators=(',',':')),file=f)
    for p in (PLAN,HERE/'run.py',HERE/'run.sh',OUT/'events.jsonl'):
        shutil.copy(p,D)
    shutil.copy(HERE/'nodes_verify.py',D/'verify.py')
    shutil.copytree(NIGHT/'review/jungle_nnue',D/'jungle_nnue',dirs_exist_ok=True)
    scores=verify.compute(D)
    write(D/'scores.json',scores)
    y=scores['delta']
    report=['# 同开局节点预算诊断','',f"2026-12-23，{scores['n']} 个开局，E 对 R。低档沿用夜间内赛。"]
    for label,tier in [('3072','main'),('21194','standard')]:
        v=scores[tier]
        report.append(f"{label} 节点胜和负 {v['wdl']}，得分率 {v['score'][0]:.2%}，平均完成深度 {v['mean_depth']:.2f}。")
    report.append(f"高减低 {100*y[0]:+.2f} 个百分点，95% 区间 [{100*y[1]:+.2f}, {100*y[2]:+.2f}]。仅作同对手预算诊断。")
    report.append("解压后运行 python3 -B verify.py。需要 Python 3.11+ 和 NumPy。")
    write(D/'00-START.md','\n\n'.join(report)+'\n')
    write(D/'SHA256SUMS',''.join(sha(p)+'  '+str(p.relative_to(D))+'\n' for p in sorted(D.rglob('*'))
                                 if p.is_file() and p.name!='SHA256SUMS'))
    tmp=PACK.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(D.rglob('*')):
            if p.is_file():
                z.write(p,p.relative_to(D))
    checked=check(tmp)
    require(checked['passed'] and checked['replayed']==8*seal['n'],'count')
    tmp.replace(PACK)
    write(OUT/'verified.json',checked)
    write(OUT/'archive.json',dict(name=PACK.name,sha256=sha(PACK),bytes=PACK.stat().st_size))
    shutil.copy(D/'00-START.md',OUT/'results.md')


def execute(_):
    ctl.tick('核查来源与时限',stage='H0-check',protocol='J30-nodes',deadline=CFG['deadline'],dispatch_until=1797981600)
    seal=bind()
    if seal is None:
        ctl.tick('剩余时间不足，跳过节点诊断',OUT/'budget.json',status='SKIPPED')
        return
    ctl.tick('同开局增加双方节点预算',stage='H1',freeze_sha256=sha(OUT/'freeze.json'),targets=dict(standard=4*seal['n']))
    matches(dict(standard=(seal['rows'],21194,['E-R'])),seal['models'],LIMIT,
            fingerprint(seal),dict(standard=dict(n=10,rolling=False)))
    ctl.tick('重放复核两档比赛',stage='H2')
    review(seal)
    ctl.tick('本轮诊断完成，停止',OUT/'archive.json',status='COMPLETE',pending_job=None)


if __name__=='__main__':
    if sys.argv[1]=='verify':
        require(sha(PACK)==read(OUT/'archive.json')['sha256'],'archive')
        print(check(PACK))
    else:
        ctl.main(execute)
