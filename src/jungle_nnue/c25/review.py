"""Seal experiment evidence and verify in an isolated directory."""
import shutil
from pathlib import Path
from statistics import mean
from ..c23 import control as ctl, jobs
from ..c23.control import ROOT, OUT, KIT, CFG, read, write, require, sha
from ..c23.logic import fingerprint
from ..c23.review import DEST,line,packmoves,stats
from ..c24.review import tournament,package
from .pipeline import parents,PREV


def collection(book):
    write(DEST/'openings.json',{s:[[r['seed'],packmoves(r['moves'])] for r in seq] for s,seq in book.items()})
    write(DEST/'opening-exclusions.json',jobs.get(OUT/'queues.gz')['rejected'])
    lock=read(OUT/'indices.json')
    require(sha(OUT/'ledger.gz')==lock['ledger'],'ledger')
    ledger=jobs.get(OUT/'ledger.gz')
    write(DEST/'admission.json',ledger)
    with (DEST/'collection.jsonl').open('w') as h:
        for r in ledger:
            p=OUT/'raw'/r['split']/(r['key']+'.json.gz')
            require(sha(p)==r['sha'],'raw')
            x=jobs.get(p)
            src='self-'+str(x['seed']) if x['pair']=='G1-G1' else ('dev' if x['stage']=='dev' else 'all')
            require(x['freeze']==lock['freeze'] and src==r['source'] and x['family']==r['family'],'producer')
            line(h,dict(family=x['family'],source=src,moves=packmoves(x['moves']),end=x['end'],nodes=x['nodes'],
                reject=x['reject'],turns=[[t[k] for k in ('move','side','v','kind','depth','nodes')] for t in x['turns']]))
    info=dict(games=len(ledger))
    seen=set()
    control={}
    for k in ['dev','all']+[f'self-{s}' for s in CFG['seeds']]:
        require(sha(OUT/(k+'.gz'))==lock[k],'index')
        rows=jobs.get(OUT/(k+'.gz'))
        info[k]=stats(rows)
        if k!='dev':
            seen.update(r['key'] for r in rows)
        if k=='all':
            control={r['id']:r['q'] for r in rows}
        if k.startswith('self'):
            delta=[abs(r['q']-control[r['id']]) for r in rows if r['id'] in control]
            info[k].update(shared=len(delta),mae=mean(delta) if delta else None)
        with (DEST/(k+'.jsonl')).open('w') as h:
            for r in rows:
                line(h,[r[v] for v in ('family','slot','ply','id','q','z','quiet')])
    write(DEST/'data.json',info)
    return seen


def decide(tables):
    main=tables['main']['scores']
    high=tables['standard']['scores']
    m=tables['external']['diffs']['A-Misty/G1-Misty']
    return dict(primary=main['A-C']['ci'][0]>.5 and min(main['A-C']['seed'].values())>.5,
                main=all(main[k]['rate']>.5 for k in ('A-G1','A-H0')),
                high=all(high[k]['rate']>.5 for k in ('A-C','A-G1','A-H0')),
                external=m['delta']>=0 and m['wdl'][2]<=.02)


def report(tables):
    gates=decide(tables)
    write(DEST/'decision.json',gates)
    data=read(DEST/'data.json')
    lines=['# C25 第二代搜索蒸馏','2026-12-21',
           '通过复验门槛，建议独立重做一次。' if all(gates.values()) else '未通过全部门槛，暂缓第三代。',
           'G1 为 C24 R2，Mix 为固定 R3 参考。A 从 G1 学习 G1 新经验，C 从同一个 G1 学习 H0 新经验。两路都只学搜索分。主检验看常规 A-C。保护条件见 RUN.md。',
           '采集记录共 %d 条，含失衡拒绝。每份模型用 1024 族共 16384 个局面，各走 1024 步。'%data['games']]
    for seed in CFG['seeds']:
        r=data[f'self-{seed}']
        lines.append(f"{seed} 与 H0 共同选到 {r['shared']} 个相同局面，搜索目标平均绝对差 {r['mae']}。")
    for tier,title in [('main','3072 节点'),('standard','21194 节点'),('external','Misty 固定节点')]:
        t=tables[tier]
        lines.extend(['## '+title,'|左方对右方|胜/和/负|得分|族 95% 区间|两条亲本线得分|','|---|---|---|---|---|'])
        for k,r in t['scores'].items():
            seeds=' / '.join(f'{v:.2%}' for v in r['seed'].values())
            lines.append(f"|{k}|{r['wdl']}|{r['rate']:.2%}|{r['ci'][0]:.2%} 至 {r['ci'][1]:.2%}|{seeds}|")
        lines.extend(['','|同开局得分差|百分点|95% 区间|负率变化百分点|','|---|---|---|---|'])
        for k,r in t['diffs'].items():
            lines.append(f"|{k}|{100*r['delta']:+.2f}|{100*r['ci'][0]:+.2f} 至 {100*r['ci'][1]:+.2f}|{100*r['wdl'][2]:+.2f}|")
        lines.append('')
    lines.append('区间按开局族重采样。除主指标外均用于诊断。各节点档使用不同开局，无法单独归因于节点数。H0 保持不变。')
    write(DEST/'results.md','\n'.join(x+'\n' if not x.startswith('|') else x for x in lines))


def deliver(book):
    require(DEST.parent==OUT and jobs.native_spec()==read(OUT/'manifest.json')['binding']['spec'],'H0')
    require(parents()==read(OUT/'manifest.json')['binding']['references'],'parents')
    DEST.mkdir(exist_ok=True)
    for name in ('RUN.md','research.md','README.md','protocol.json','deferred.md'):
        shutil.copy(KIT/name,DEST/name)
    for name in ('freeze.json','manifest.json','indices.json','dev-H0.json','models.json',
                 'preflight.json','historical-hits.json','history.json','prior.json','prior24.json','roster.json'):
        shutil.copy(OUT/name,DEST/name)
    src=Path(__file__).parent
    shutil.copy(src/'verify.py',DEST/'verify.py')
    for sub in ('c23','c24','c25'):
        for file in (src.parent/sub).glob('*.py'):
            dest=DEST/'jungle_nnue'/sub
            dest.mkdir(parents=True,exist_ok=True)
            shutil.copy(file,dest/file.name)
    for name in ('captures.py','engine/rules.py','engine/game.py'):
        dest=DEST/'jungle_nnue'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy(src.parent/name,dest)
        (dest.parent/'__init__.py').touch()
    for name in ('c25.py','c25.sh'):
        shutil.copy(ROOT/'scripts'/name,DEST/name)
    write(DEST/'parents.json',{s:read(PREV/'fit'/name/'result.json')['weights'] for s,name in CFG['parents'].items()})
    audit={}
    for folder in sorted((OUT/'fit').iterdir()):
        dest=DEST/'fit'/folder.name
        dest.mkdir(parents=True,exist_ok=True)
        for name in ('config.json','result.json','curve.csv'):
            shutil.copy(folder/name,dest/name)
        result=read(folder/'result.json')
        require(result['key']==fingerprint(read(folder/'config.json')) and
                all(sha(ROOT/x['path'])==x['sha256'] for x in result['ref'].values()),'model')
        require(all(sha(folder/'native'/k)==v for k,v in result['hashes'].items()),'buffers')
        hashes=[sha(folder/f'step-{i:04}.pt') for i in range(64,1025,64)]
        require(hashes==[read(folder/f'step-{i:04}.json')['sha256'] for i in range(64,1025,64)],'checkpoints')
        audit[folder.name]=hashes
    write(DEST/'checkpoints.json',audit)
    seen=collection(book)
    tables={tier:tournament(tier,book,seen) for tier in ('main','standard','external')}
    report(tables)
    ctl.tick('空目录核验',DEST/'results.md')
    package('C25-review-compact-20261221.zip')
    shutil.copy(DEST/'results.md',OUT/'results.md')
    ctl.tick('完整归档已核验，H0 保持原状',OUT/'archive.json',status='COMPLETE')
