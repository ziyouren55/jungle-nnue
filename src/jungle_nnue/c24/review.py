"""C24 collect evidence, re-adjudicate raw records and package a portable review."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from ..c23 import control as ctl, jobs
from ..c23.control import ROOT, OUT, KIT, CFG, read, write, require, sha
from ..c23.logic import family,fingerprint
from ..c23.review import collection,DEST,line,packmoves
from ..engine.native_misty import parse_reply,fen
from .match import schedule
from .score import analyze,decision


def tournament(tier,book,seen):
    scores=[]
    ids=[r['id'] for r in book[tier]]
    collisions=positions=0
    with (DEST/(tier+'.jsonl')).open('w') as h:
        for i,work in enumerate(schedule(book,tier,sha(OUT/'freeze.json'))):
            block=read(OUT/'blocks'/f'{tier}-{i:02}.json')
            require(block['keys']==[j['key'] for j in work],'order')
            for j,checksum in zip(work,block['hashes'],strict=True):
                p=jobs.path(j)
                require(sha(p)==checksum,'game digest')
                x=jobs.get(p)
                g=jobs.validate(j,x)
                require(len(g.moves)==len(x['turns'])+16,'length')
                for step,t in enumerate(x['turns'],16):
                    q=g.positions[step]
                    require(t['side']==q.side and t['move']==x['moves'][step],'root')
                    if tier=='external' and q.side!=j['side']:
                        limits=CFG['misty']['limits']
                        require(t['actor']=='Misty' and t['request_fen']==fen(q) and
                                t['request_go']=='go depth 24 movetime 0 nodes 200001 noise 0 seed 1729' and
                                parse_reply(t['response_lines'],q,limits)['move']==t['move'],'misty')
                    else:
                        require(t['nodes']<=j['nodes'] and t['move']==t['pv'][0] and t['depth']>=1,'search')
                hits=sum(family(p) in seen for p in g.positions[17:-1])
                collisions+=hits
                positions+=len(g.positions[17:-1])
                row={k:x[k] for k in ('family','pair','seed','side','result')}
                scores.append(row)
                line(h,dict(**row,end=x['end'],moves=packmoves(x['moves']),nodes=x['nodes'],hits=hits))
            ctl.tick(f'核验 {tier} 第 {i+1} 批')
    with (DEST/(tier+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,['pair','seed','family','side','result'])
        w.writeheader()
        w.writerows(scores)
    table=analyze(scores,ids,CFG,tier=='external')
    table['overlap']=[collisions,positions]
    write(DEST/(tier+'-scores.json'),table)
    return table


def report(tables):
    dec=decision(tables)
    write(DEST/'decision.json',dec)
    d=read(DEST/'data.json')
    text=['# C24 自主续训复验与标签互战','','2026-12-20 启动。','',
        f"新采 {d['games']} 盘，训练 1024 族、开发 128 族，合计 {d['eligible']['n']} 个去重根。三组共用 16384 条普通样本，两个种子各更新 1024 步，导出 6 份末点。共 14720 盘正式比赛。",'',
        'R1 只用自对弈终局，R2 只用 H0 搜索分，R3 各半。初始化均为混合监督 H0。胜率只算胜，得分率含半和。每族等权，每个区间只反映开局差异。']
    for tier,title in [('main','常规内赛，512 族，每手 3072 节点'),('standard','高节点内赛，64 族，每手 21194 节点'),
                       ('external','独立 Misty 赛，64 族，学生 21194 节点，Misty 200001 节点')]:
        text+=['','## '+title,'','| 左方对右方 | 胜/和/负 | 胜率 | 得分率 | 95% 区间 | 两种子得分 |',
               '|---|---:|---:|---:|---|---|']
        for name,x in tables[tier]['scores'].items():
            text.append(f"| {name} | {'/'.join(map(str,x['wdl']))} | {x['wdl'][0]/x['n']:.2%} | {x['rate']:.2%} | "+
                        ' 至 '.join(f'{v:.2%}' for v in x['ci'])+' | '+' / '.join(f'{v:.2%}' for v in x['seed'].values())+' |')
        if tier=='main':
            text+=['','同时校正三次互战后的 98.33% 区间如下。','']
            for name in CFG['pairs'][3:]:
                text.append('- '+name+' 为 '+' 至 '.join(f'{v:.2%}' for v in tables[tier]['scores'][name]['adjusted']))
        text+=['','同开局同色配对差值，单位为百分点。','']
        for name,x in tables[tier]['diffs'].items():
            text.append(f"- {name} 得分差 {100*x['delta']:+.2f}，95% 区间 {100*x['ci'][0]:+.2f} 至 {100*x['ci'][1]:+.2f}。胜、和、负率变化 "+
                        '、'.join(f'{100*v:+.2f}' for v in x['wdl'])+'。')
        hits,total=tables[tier]['overlap']
        text+=['',f'开局后自然碰撞 {hits}/{total}，全部保留。']
    text+=['','## 预注册判断','',
           'R3 对 H0 常规复现'+('通过。' if dec['gates']['R3']['replicated'] else '未通过。'),
           '常规直接占优组为 '+str(dec['superior'] or '无')+'。',
           ('建议将 '+dec['trial']+' 用于下一轮第二代试点。' if dec['trial'] else '没有组同时满足全部条件，暂缓第二代。'),
           'Misty 采用固定节点，未匹配墙钟。H0 两色共 128 盘，只执行一次。外部区间跨零的差值仅作探索。外部结果不能代表其他对手。正式 H0 保持原状。']
    write(DEST/'results.md','\n'.join(text)+'\n')


def package(filename='C24-review-compact-20261220.zip'):
    for name in ('STATE.json','NEXT.md'):
        shutil.copy(OUT/name,DEST/name)
    write(DEST/'checksums.sha256',''.join(sha(p)+'  '+str(p.relative_to(DEST))+'\n'
          for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='checksums.sha256'))
    path=OUT/filename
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


def deliver(book):
    require(DEST.parent==OUT and jobs.native_spec()==read(OUT/'manifest.json')['binding']['spec'],'H0')
    DEST.mkdir(exist_ok=True)
    for name in ('RUN.md','README.md','protocol.json','deferred.md'):
        shutil.copy(KIT/name,DEST/name)
    for name in ('freeze.json','manifest.json','indices.json','dev-H0.json','models.json',
                 'preflight.json','historical-hits.json','history.json','prior.json'):
        shutil.copy(OUT/name,DEST/name)
    src=Path(__file__).parent
    shutil.copy(src/'verify.py',DEST/'verify.py')
    for sub in ('c23','c24'):
        for file in (src.parent/sub).glob('*.py'):
            dest=DEST/'jungle_nnue'/sub
            dest.mkdir(parents=True,exist_ok=True)
            shutil.copy(file,dest/file.name)
    for name in ('captures.py','engine/rules.py','engine/game.py'):
        dest=DEST/'jungle_nnue'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy(src.parent/name,dest)
        (dest.parent/'__init__.py').touch()
    for name in ('c24.py','c24.sh'):
        shutil.copy(ROOT/'scripts'/name,DEST/name)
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
    package()
    shutil.copy(DEST/'results.md',OUT/'results.md')
    ctl.tick('完整归档已核验，H0 保持原状',OUT/'archive.json',status='COMPLETE')
