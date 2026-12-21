"""Re-adjudicate sealed records and hand off a self-contained replay kit."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import score
import timing_report
from ..c23.logic import (replay,fingerprint,family,Game,Move,initial_position,outcome,adjudicate)
from ..c26.cycles import loops,describe
from ..engine.native_misty import fen,parse_reply
from .common import (OUT,ROOT,D,KIT,SOURCE,CFG,read,write,sha,ctl,require,jobs,load,SEEDS,STAGES)
from .dispatch import timetable,blocks,summary
from .fork import validate

TARGET=OUT/'J28-C30-review-compact.zip'


def line(h,x):
    print(json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False),file=h)


def pack(ms):
    return ''.join(chr(33+n) for xy in ms for n in xy)


def training():
    for sub in ['models','fit','slots','c27','timings']:
        (D/sub).mkdir(exist_ok=True)
    for p in (OUT/'timings').glob('*.json'):
        shutil.copy(p,D/'timings')
    for f in (OUT/'models').iterdir():
        if not (f/'result.json').exists():
            continue
        dest=D/'models'/f.name
        dest.mkdir(exist_ok=True)
        r=read(f/'result.json')
        require(all(sha(ROOT/x['path'])==x['sha256'] for x in r['ref'].values())
                and all(sha(f/'native'/k)==v for k,v in r['hashes'].items()),'export binding')
        shutil.copy(f/'result.json',dest)
    for f in (OUT/'fit').iterdir():
        dest=D/'fit'/f.name
        dest.mkdir(exist_ok=True)
        for k in ['curve.json','config.json']:
            if (f/k).exists():
                shutil.copy(f/k,dest)
        checkpoints=[]
        for p in sorted(f.glob('step-*.json')):
            x=read(p)
            require(sha(p.with_suffix('.pt'))==x['sha256'],'checkpoint')
            checkpoints.append(x)
        write(dest/'checkpoints.json',checkpoints)
    for p in (OUT/'samples').glob('*.json'):
        n=16 if p.stem[0] in 'WUT' else 64 if p.stem[0]=='D' else int(p.stem.split('-')[0][1:])
        shutil.copy(p,D/'slots')
        with (D/'slots'/(p.stem+'.jsonl')).open('w') as h:
            for i,r in enumerate(load(p.with_suffix('.gz'),read(p)['sha'])):
                line(h,[r['family'],i%n,r['ply'],r['id'],r['q'],r['z'],r['origin']])
    for tier in ['train','fork']:
        with (D/(tier+'.jsonl')).open('w') as h:
            for path in sorted((OUT/'raw'/tier).glob('*.json.gz')):
                r=read(path.with_suffix('.receipt'))
                x=load(path,r['sha'])
                item=dict(key=x['key'],sha=r['sha'],family=x['family'],seed=x['seed'],end=x['end'],
                          moves=pack(x['moves']),seconds=x['seconds'],turns=[[t[k] for k in ('v','kind','nodes','depth')]
                            for t in x['turns']])
                if tier=='train':
                    item.update(reject=x['reject'])
                else:
                    validate(x)
                    item.update(root=len(x['prefix']),source=x['source'],forced=x['forced'],ranks=x['ranks'])
                line(h,item)


def games(table,tag,root,history):
    cycles={}
    timing={}
    collisions={}
    for tier,args in table.items():
        receipts=[]
        hits=0
        with (root/(tier+'.jsonl')).open('w') as h,(root/(tier+'.csv')).open('w',newline='') as csvfile:
            w=csv.DictWriter(csvfile,['pair','seed','family','side','result'])
            w.writeheader()
            for i,group in enumerate(blocks(tier,args,tag)):
                doc=read(OUT/'blocks'/f'{tier}-{i:02}.json')
                for j,(k,digest) in zip(group,doc,strict=True):
                    p=jobs.path(j)
                    r=read(p.with_suffix('.receipt'))
                    require(k==j['key'] and r['sha']==digest,'receipt')
                    receipts.append(r)
                    x=load(p,digest)
                    g=jobs.validate(j,x)
                    require(len(g.moves)==16+len(x['turns']),'move count')
                    for l,t in enumerate(x['turns'],16):
                        pos=g.positions[l]
                        require(t['move']==x['moves'][l] and t['side']==pos.side,'side')
                        if tier.endswith('external') and pos.side!=x['side']:
                            require(t['request_fen']==fen(pos) and t['request_go']=='go depth 24 movetime 0 nodes 200001 noise 0 seed 1729'
                                 and parse_reply(t['response_lines'],pos,CFG['misty']['limits'])['move']==t['move'],'Misty')
                        else:
                            require(t['nodes']<=j['nodes'] and t['move']==t['pv'][0] and t['depth']>=1,'engine')
                    row={k:x[k] for k in w.fieldnames}
                    w.writerow(row)
                    first,longest=loops(g)
                    info={}
                    c=cycles.setdefault(x['pair'],Counter())
                    y=x['result']
                    c[y]+=1
                    if first:
                        c[y+'_loop']+=1
                        c[y+'_long']+=longest['length']>=60
                        pos=g.positions[first['start']]
                        stats=describe(pos,x['side'])
                        cat=['neither','us','them','both'][int(stats['us']['near']>0)+2*int(stats['them']['near']>0)]
                        change=g.positions[first['stop']].side if first['stop']<len(g.moves) else None
                        info=dict(near=cat,first_change=change)
                        c[y+'_'+cat]+=1
                        c[y+'_break_'+('none' if change is None else 'us' if change==x['side'] else 'them')]+=1
                    overlap=sum(family(pos) in history for pos in g.positions[17:])
                    hits+=overlap
                    line(h,dict(**row,**info,key=x['key'],nodes=x['nodes'],moves=pack(x['moves']),seconds=x['seconds'],
                                sha=digest,end=x['end'],first=first,longest=longest,hits=overlap))
                ctl.tick(f'核对 {tier} 第 {i+1} 批')
        collisions[tier]=hits
        timing[tier]=read(OUT/(tier+'-time.json'))
        write(root/(tier+'-throughput.json'),summary(receipts,timing[tier][0]))
    write(root/'cycles.json',cycles)
    if root==D:
        examples={}
        data={}
        for line_text in (root/'external.jsonl').read_text().splitlines():
            x=json.loads(line_text)
            if x['pair'][0] in 'UT':
                data.setdefault((x['family'],x['seed'],x['side']),{})[x['pair'][0]]=x
        from ..c26.cycles import decode
        for k,pair in sorted(data.items()):
            u,t=pair['U'],pair['T']
            code=u['result']+t['result']
            if code in ['DW','DL','WD','LD'] and len(examples.setdefault(code,[]))<3:
                i=next(i for i,(a,b) in enumerate(zip(decode(u['moves']),decode(t['moves']))) if a!=b)
                examples[code].append(dict(U=u,T=t,diverge=i+1))
        write(root/'cases.json',examples)
    write(root/'hits.json',collisions)
    write(root/'stage_times.json',timing)
    if root==D:
        write(D/'costs.json',timing_report.report(D))


def c27(book,history):
    d=D/'c27'
    table=timetable(book)
    tag=fingerprint([sha(OUT/'freeze.json'),read(OUT/'c27-roster.json')])
    write(d/'schedule.json',dict(tag=tag,tiers={k:dict(ids=[r['seed'] for r in v[0]],nodes=v[1],pairs=v[2])
          for k,v in table.items()}))
    games(table,tag,d,history)
    groups={}
    ext={}
    for tier,(rows,n,pairs) in table.items():
        by={(r['pair'],r['family'],int(r['seed']),int(r['side'])):'LDW'.index(r['result'])/2
            for r in csv.DictReader((d/(tier+'.csv')).read_text().splitlines())}
        for pair in pairs:
            v=np.array([[by[pair,r['id'],s,c] for s in SEEDS for c in [-1,1]] for r in rows])
            if tier.endswith('external'):
                ext[pair[:2]]=v
            groups.setdefault(pair,[]).append(v)
    report={}
    for k,v in groups.items():
        t=np.concatenate(v)
        report[k]=dict(wdl=[int((t==i).sum()) for i in [1,.5,0]],score=score.boot(len(t))(t))
    diff=ext['B6']-ext['B3']
    report.update(primary=score.boot(len(diff))(diff),seed=diff.reshape(-1,2,2).mean(axis=(0,2)).tolist())
    write(d/'results.json',report)
    return report


def evidence():
    D.mkdir(exist_ok=True)
    for p in OUT.glob('*.json'):
        if p.name not in ('STATE.json','archive.json','verified.json'):
            shutil.copy(p,D)
    q=jobs.get(OUT/'queues.gz')
    write(D/'openings.json',q['queues'])
    write(D/'exclusions.json',q['rejected'])
    for sub in ['c23','c24','c25','c26','engine','j28','']:
        dest=D/'jungle_nnue'/sub
        dest.mkdir(parents=True,exist_ok=True)
        (dest/'__init__.py').touch()
        src=ROOT/'src/jungle_nnue'/sub
        for p in src.glob('*.py'):
            if p.name!='__init__.py' and (sub or p.name=='captures.py'):
                shutil.copy(p,dest)
    for p in SOURCE.glob('*.py'):
        shutil.copy(p,D)
    shutil.copy(ROOT/'src/jungle_nnue/j28/verify.py',D)
    for f in ['j28.py','j28.sh']:
        shutil.copy(ROOT/'scripts'/f,D)
    for f in ['RUN.md','deferred.md']:
        shutil.copy(KIT/f,D)
    for p in SOURCE.glob('Jungle*.md'):
        shutil.copy(p,D)


def ci(r):
    return f"{100*r[0]:+.2f}（{100*r[1]:+.2f} 至 {100*r[2]:+.2f}）"


def report(scores,previous,decision):
    dif=scores['differences']
    q=dif['T-U']
    status='建议独立复验' if decision['confirm'] else '未通过复验条件'
    finding='有效差异不足' if decision['low_contrast'] else '有正向证据' if q['score'][1]>0 else '负向证据' if q['score'][2]<0 else '证据不足'
    sp=read(OUT/'speed.json')['policy']
    change='，'.join(k+' '+str(round(3600/v['baseline']))+' → '+str(round(3600/v['slower'])) for k,v in sp.items() if 'slower' in v)
    rows=['# J28v1 复核摘要','2026-12-21 启动',
          f"C27 {read(OUT/'c27.json')['status']}。"+('B6 减 B3 对 Misty 得分差 '+ci(previous['primary'])+' 个百分点。' if previous else '详见缺项。'),
          f"C30 {ctl.s['profile']} 档，{ctl.s['games']} 盘。累计至打包前 {ctl.elapsed()/3600:.2f} 小时。测速基准至采用配置每小时盘数（取慢轮）为 "+change+'。',
          f"1. 主检验 T 减 U 对 Misty 得分差 {ci(q['score'])} 个百分点，{finding}。{status}。区间按新开局族重采样，固定两条亲本线。",
          f"两条线 {q['seed'][0]:+.2%}、{q['seed'][1]:+.2%}，执 −1 与 +1 分别为 {q['side_minus_plus'][0]:+.2%}、{q['side_minus_plus'][1]:+.2%}。胜率差 {ci(q['W'])}，负率差 {ci(q['L'])}，单位均为百分点。",
          f"2. 同曝光下广覆盖 W 减密集 D 为 {ci(dif['W-D']['score'])} 个百分点，包含密度和开局数的共同变化。",
          f"3. 随机分支 U 减 W 为 {ci(dif['U-W']['score'])}，循环附近分支 T 减 W 为 {ci(dif['T-W']['score'])} 个百分点。外部采用固定节点，双方未等时。",
          '|模型|对 Misty 胜和负|得分率|\n|---|---|---|\n'+'\n'.join(f"|{k}|{r['WDL']}|{r['score']:.2%}|" for k,r in scores['external'].items()),
          '下一步建议'+('更换数据与亲本复验。' if decision['confirm'] else '先核对分支有效样本及其覆盖，再决定是否扩大。')+'不自动换代。保留正式 H0。',
          '在解压根目录用 Python 3.11+ 和 NumPy 执行 python3 -B verify.py。检查谱、样本标签、首批损失与统计。旧谱、历史保护全库、搜索响应和模型权重仅原机可复核。']
    write(D/'00-START.md','\n\n'.join(rows)+'\n')


def independent(d):
    return json.loads(subprocess.check_output([sys.executable,'-B','-I','-c',
        'import sys,runpy;sys.path.insert(0,".");runpy.run_path("verify.py",run_name="__main__")'],cwd=d))


def check(p=TARGET):
    if p==TARGET:
        require(sha(p)==read(OUT/'archive.json')['sha256'],'zip')
    with tempfile.TemporaryDirectory(dir=OUT) as temp,zipfile.ZipFile(p) as z:
        require(z.testzip() is None,'CRC')
        z.extractall(temp)
        return independent(temp)


def deliver(book,a):
    evidence()
    training()
    from .common import earlier
    from ..c23.history import blocked
    history=earlier()
    history.update(blocked())
    previous=c27(book,history) if read(OUT/'c27.json')['status']=='COMPLETE' else None
    for f in read(OUT/'admission.json')['accepted']:
        for s in SEEDS:
            history.update(jobs.get(OUT/'groups'/f'{f}-{s}.gz')['visited'])
    games(timetable(book,a),fingerprint(read(OUT/'match-freeze.json')),D,history)
    del history
    scores=score.results(D)
    write(D/'scores.json',scores)
    low=any(r['low_contrast'] for r in read(OUT/'contrast.json').values())
    gates=scores['numeric_checks_only']
    decision=dict(low_contrast=low,confirm=not low and all(gates.values()),gates=gates,deploy=False)
    write(D/'decision.json',decision)
    speed=read(OUT/'speed.json')
    net=-speed['elapsed']
    for k,r in speed['policy'].items():
        if 'slower' in r:
            net+=(r['baseline']-r['slower'])*read(D/'costs.json')[k]['games']
    write(D/'speed-balance.json',dict(estimated_net_seconds_for_C30=net,probe_seconds=speed['elapsed']))
    write(D/'events-before-verification.jsonl',(OUT/'events.jsonl').read_bytes())
    write(D/'missing.json',[] if previous else ['C27 incomplete'])
    def snapshot():
        report(scores,previous,decision)
        write(D/'STATE.json',dict(ctl.s,status='COMPLETE',next_action='保留 H0，按协议停止',active_seconds=ctl.elapsed()))
        write(D/'NEXT.md','J28v1 S6 COMPLETE\n保留 H0。\n')
        write(D/'SHA256SUMS',''.join(sha(p)+'  '+str(p.relative_to(D))+'\n' for p in sorted(D.rglob('*'))
                                    if p.is_file() and p.name!='SHA256SUMS'))
    ctl.tick('独立重放与样本、计分复核',D/'scores.json')
    snapshot()
    first=independent(D)
    write(D/'verification.json',first)
    ctl.tick('空目录复核',D/'verification.json')
    snapshot()
    temp=TARGET.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(D.rglob('*')):
            if p.is_file():
                z.write(p,p.relative_to(D))
    require(check(temp)==first,'clean replay')
    temp.replace(TARGET)
    write(OUT/'verified.json',first)
    write(OUT/'archive.json',dict(name=TARGET.name,size=TARGET.stat().st_size,sha256=sha(TARGET)))
    shutil.copy(D/'00-START.md',OUT/'results.md')
    ctl.tick('归档核验完成，保留 H0',OUT/'archive.json',status='COMPLETE')
