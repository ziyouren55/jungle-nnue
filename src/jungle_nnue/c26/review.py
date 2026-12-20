"""Local raw audit, independent reconstruction and atomic handoff."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from ..c23 import jobs,control as ctl
from ..c23.control import ROOT,OUT,CFG,KIT,read,write,require,sha
from ..c23.logic import family
from ..c23.history import blocked
from ..c24.pipeline import old_keys
from ..c24.match import schedule
from ..engine.native_misty import parse_reply,fen
from .inputs import SOURCE,LAST,TIERS,ARCHIVE,ZIP
from .cycles import diagnose,loops,game

D=OUT/'review'
TARGET=OUT/'C26-review-compact-20261221.zip'


def pack(ms):
    return ''.join(chr(n+33) for m in ms for n in m)


def dump(p,rows):
    write(p,''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in rows))


def collect(book,tag):
    prior=blocked()
    prior.update(old_keys())
    for p,key in [(ARCHIVE,'prior24'),(ZIP,'prior25')]:
        prior.update(old_keys(p,key,('collection',*TIERS)))
    stats={}
    for tier in TIERS:
        rows=[]
        collisions=positions=0
        for i,work in enumerate(schedule(book,tier,tag)):
            block=read(OUT/'blocks'/f'{tier}-{i:02}.json')
            require(block['keys']==[j['key'] for j in work] and block['freeze']==tag,'order')
            for j,h in zip(work,block['hashes'],strict=True):
                p=jobs.path(j)
                require(sha(p)==h==p.with_suffix('.sha').read_text(),'raw')
                x=jobs.get(p)
                g=jobs.validate(j,x)
                require(len(x['turns'])+16==len(x['moves']),'turns')
                for k,t in enumerate(x['turns'],16):
                    pos=g.positions[k]
                    require(t['side']==pos.side and t['move']==x['moves'][k] and t['seconds']>=0,'move')
                    if tier=='external' and pos.side!=j['side']:
                        require(t['actor']=='Misty' and t['request_fen']==fen(pos) and
                                t['request_go']=='go depth 24 movetime 0 nodes 200001 noise 0 seed 1729' and
                                parse_reply(t['response_lines'],pos,CFG['misty']['limits'])['move']==t['move'],'misty')
                    else:
                        require(0<t['nodes']<=j['nodes'] and t['move']==t['pv'][0] and t['depth']>=1,'search')
                hits=sum(family(p) in prior for p in g.positions[17:])
                collisions+=hits
                positions+=len(g.positions[17:])
                actors=[a if a in ('H0','Misty') else a+'-'+str(j['seed']) for a in j['pair'].split('-')]
                rows.append(dict(**{k:x[k] for k in ('key','family','seed','side','pair','nodes','result','end','seconds')},
                                 actors=actors,prefix=pack(j['prefix']),moves=pack(x['moves']),hits=hits,sha256=h,
                                 raw=str(p.relative_to(ROOT)),misty_nodes=200001 if tier=='external' else None))
            ctl.tick(f'原始棋谱核验 {tier} 第 {i+1} 批')
        dump(D/(tier+'.jsonl'),rows)
        with (D/(tier+'.csv')).open('w',newline='') as h:
            w=csv.DictWriter(h,['pair','seed','family','side','result'],extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        stats[tier]=dict(hits=collisions,positions=positions)
    write(D/'overlap.json',stats)


def evidence():
    D.mkdir(exist_ok=True)
    for k in [*read(OUT/'freeze.json')['digests'],'freeze.json','roster.json','models.json','dev-H0.json']:
        if k!='queues.gz':
            shutil.copy(OUT/k,D/k)
    q=jobs.get(OUT/'queues.gz')
    write(D/'openings.json',q['queues'])
    write(D/'exclusions.json',q['rejected'])
    for s in CFG['seeds']:
        shutil.copy(LAST/'review'/f'self-{s}.jsonl',D)
    shutil.copy(LAST/'review'/'parents.json',D)
    checkpoints={}
    for folder in (OUT/'fit').iterdir():
        dest=D/'fit'/folder.name
        dest.mkdir(parents=True,exist_ok=True)
        for name in ['config.json','result.json','curve.csv']:
            shutil.copy(folder/name,dest/name)
        result=read(dest/'result.json')
        lam=read(dest/'config.json')['lam']
        examples=[]
        for x in result['examples']:
            target=lam*x['q']+(1-lam)*x['z']
            w,l,d=x['wld']
            examples.append(dict(**x,target=target,loss=abs(w+.5*d-target)**2.5))
        write(dest/'first.json',examples)
        checkpoints[folder.name]=[read(p) for p in sorted(folder.glob('step-*.json'))]
    write(D/'checkpoints.json',checkpoints)
    src=ROOT/'src/jungle_nnue'
    for sub in ('c23','c24','c25','c26','engine',''):
        dest=D/'jungle_nnue'/sub
        dest.mkdir(parents=True,exist_ok=True)
        files=['rules.py','game.py','native_misty.py'] if sub=='engine' else (['captures.py'] if not sub else
              [p.name for p in (src/sub).glob('*.py') if p.name!='__init__.py'])
        (dest/'__init__.py').touch()
        for name in files:
            shutil.copy(src/sub/name,dest/name)
    shutil.copy(src/'c26/verify.py',D)
    for k in ['paired_score.py','audit_rows.py','test_score.py']:
        shutil.copy(SOURCE/k,D)
    for k in ['c26.sh','c26.py']:
        shutil.copy(ROOT/'scripts'/k,D)
    for k in ['deferred.md','RUN.md']:
        shutil.copy(KIT/k,D)


def diagnostic():
    draws=long=found=0
    for p in (ARCHIVE,ZIP):
        with zipfile.ZipFile(p) as z:
            for line in z.open('external.jsonl'):
                x=json.loads(line)
                if x['result']=='D':
                    draws+=1
                    first,best=loops(game(x))
                    found+=int(first is not None)
                    long+=int(bool(best) and best['length']>=60)
    require((draws,found,long)==(686,686,669),'cycle baseline')
    write(D/'old-cycles.json',dict(draws=draws,loops=found,long=long))
    diag,items=diagnose([json.loads(s) for s in (D/'external.jsonl').read_text().splitlines()])
    write(D/'cycles.json',diag)
    dump(D/'loops.jsonl',items)
    return diag


def report(s,diag):
    q=s['contrasts']['B-A']
    def delta(x):
        return f"{100*x['point']:+.2f}（{100*x['lo']:+.2f} 至 {100*x['hi']:+.2f}）"
    text='建议新亲本与新数据独立复验。' if s['eligible_for_confirmation'] else '未通过全部门槛，暂不晋级。'
    direction='得分改善有正向证据' if q['score']['lo']>0 else '得分退化' if q['score']['hi']<0 else '证据不足，不能认定等效'
    gains=q['W']['point']/2
    saved=-q['L']['point']/2
    lines=['# C26 第二代终局反馈对照','2026-12-21',
           f"{direction}。{text} 保留 H0，不追加下一代。",
           f"{ctl.s['profile']} 档，{s['N']} 个新外部族，{ctl.s['complete']['matches']} 盘。首次接单至最终打包前 {ctl.elapsed():.0f} 秒。失败记录 {len(ctl.s['failed_jobs'])} 条，缺局 0。",
           '同一 G1 亲本和同一批自弈局面，A 纯搜索，B 逐行各半混合终局与搜索。两份 A 逐权重复现。每份训练 16384 行，1024 步。Misty 仅评测，我方 21194、对方 200001 节点上限，未校准等时。',
           f"主指标 B 减 A 对 Misty 得分差 {delta(q['score'])} 个百分点。两条线分别为 {q['seed_scores'][0]*100:+.2f}、{q['seed_scores'][1]*100:+.2f}。区间按开局族重采样，仅反映固定模型的开局波动。",
           '胜、和、负率差依次为 '+'、'.join(delta(q[k]) for k in 'WDL')+' 个百分点。',
           f"胜率变化贡献 {100*gains:+.2f} 个得分百分点，负率变化贡献 {100*saved:+.2f}。"+
           ('胜率提高有区间支持。' if q['W']['lo']>0 else '未确认胜率提高。'),
           '|模型|胜/和/负|得分率|长循环和棋占全部|\n|---|---|---|---|\n'+'\n'.join(
               f"|{a}|{r['W']}/{r['D']}/{r['L']}|{r['score']:.2%}|{diag['rates'][a]['long_draws_all']:.2%}|"
               for a,r in s['external'].items()),
           '次要配对差，单位为百分点。'+'，'.join(k+' '+delta(v['score']) for k,v in s['contrasts'].items() if k!='B-A')+'。Mix 为固定第一代参考。',
           f"同一批内部开局 B 对 A 低、高节点分别得分 {s['main']['BA']['score']:.2%}、{s['standard']['BA']['score']:.2%}，高减低 {delta(s['high_minus_low'])} 个百分点。",
           '门槛核对。'+'，'.join(k+(' 通过' if v else ' 未过') for k,v in s['gates'].items())+'。完整性由空目录复核验收。',
           '详见 scores.json 的转移矩阵（行 A 列 B），cycles.json 的全赛果统计及案例。循环仅作描述，开局后自然碰撞保留。H0 预训练集重合未知。解压后在根目录使用 Python 3.11 以上和 NumPy 执行 python3 -B verify.py。原始权重、缓存、逐手引擎记录及历史保护库仅在原机验证。']
    write(D/'00-START.md','\n\n'.join(lines)+'\n')


def checksums():
    write(D/'SHA256SUMS',''.join(sha(p)+'  '+str(p.relative_to(D))+'\n'
        for p in sorted(D.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'))


def verify(directory):
    return json.loads(subprocess.check_output([sys.executable,'-B','-I','-c',
        'import sys,runpy;sys.path.insert(0,".");runpy.run_path("verify.py",run_name="__main__")'],cwd=directory))


def check_zip(p=TARGET):
    if p==TARGET:
        require(sha(p)==read(OUT/'archive.json')['sha256'],'archive changed')
    with tempfile.TemporaryDirectory(dir=OUT) as d,zipfile.ZipFile(p) as z:
        require(z.testzip() is None,'crc')
        z.extractall(d)
        return verify(d)


def compress(p):
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(D.rglob('*')):
            if f.is_file():
                z.write(f,f.relative_to(D))


def partial(status,error):
    D.mkdir(exist_ok=True)
    missing=[]
    completed={}
    if (OUT/'freeze.json').exists() and (OUT/'queues.gz').exists():
        b=jobs.get(OUT/'queues.gz')['queues']
        book=dict(external=b.get('external',[]),main=b['internal'],standard=b['internal'])
        for tier in TIERS:
            for i,work in enumerate(schedule(book,tier,sha(OUT/'freeze.json'))):
                block=OUT/'blocks'/f'{tier}-{i:02}.json'
                if block.exists():
                    completed[block.stem]=[jobs.get(jobs.path(j))['result'] for j in work]
                for j in work:
                    if not jobs.path(j).exists():
                        missing.append(j['key'])
    write(OUT/'missing.json',dict(keys=missing,complete_blocks=completed,error=error))
    ctl.tick('保存故障与缺失清单',OUT/'missing.json',status=status,error=error[:200])
    for name in ('STATE.json','NEXT.md','missing.json','protocol.json','manifest.json','freeze.json','schedule.json'):
        if (OUT/name).exists():
            shutil.copy(OUT/name,D)
    write(D/'00-START.md',f'# C26 {status}\n\n2026-12-21\n\n未验收。{error}\n')
    write(D/'decision.json',dict(confirm=False,status=status))
    checksums()
    compress(OUT/(status+'.zip'))


def deliver(book,tag):
    evidence()
    collect(book,tag)
    scores=json.loads(subprocess.check_output([sys.executable,'-B',D/'paired_score.py',D]))
    write(D/'scores.json',scores)
    ctl.tick('复核旧循环和全赛果诊断',D/'scores.json')
    diag=diagnostic()
    write(D/'decision.json',dict(confirm=scores['eligible_for_confirmation'],gates=scores['gates'],deploy=False))
    write(D/'missing.json',[])
    ctl.tick('独立复算和空目录核验',stage='S5')
    def snapshot():
        write(D/'STATE.json',dict(ctl.s,status='COMPLETE',next_action='归档复核完成，停止',active_seconds=ctl.elapsed()))
        write(D/'NEXT.md','C26-v1 S5 COMPLETE\n复核完成，保留 H0。\n')
        report(scores,diag)
        checksums()
    snapshot()
    first=verify(D)
    write(D/'verification.json',first)
    snapshot()
    tmp=TARGET.with_suffix('.part')
    compress(tmp)
    second=check_zip(tmp)
    require(first==second,'clean replay')
    tmp.replace(TARGET)
    write(OUT/'verified.json',second)
    write(OUT/'archive.json',dict(name=TARGET.name,size=TARGET.stat().st_size,sha256=sha(TARGET)))
    shutil.copy(D/'00-START.md',OUT/'results.md')
    ctl.tick('独立复核通过，正式 H0 保持原状',OUT/'archive.json',status='COMPLETE')
