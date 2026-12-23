"""Second opening pool. Reuse the intervention worker, with separate paths and a new seal."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import json
import shutil
import time
import sys
import zipfile
from j30_cycle import run as cycle
from j30_cycle.run import ctl, jobs, ROOT, NIGHT, read, write, sha, lock, require, fingerprint, load, hardware
from jungle_nnue.c23.logic import Game, Move, initial_position
from jungle_nnue.engine.native_misty import fen,parse_reply
import recheck_verify as verify

CYCLE=cycle.OUT
NODES=ROOT/'artifacts/runs/rl-j30-nodes/20261223-v1'
OUT=ctl.OUT=cycle.OUT=jobs.OUT=ROOT/'artifacts/runs/rl-j30-recheck/20261223-v1'
cycle.OLD=NIGHT
HERE=Path(__file__).resolve().parent
PLAN=ROOT/'docs/experiments/rl-j30-night/recheck-plan.md'
ctl.STATE,ctl.STOP=OUT/'STATE.json',OUT/'STOP'
ctl.CMD='bash scripts/j30_recheck/run.sh resume'
ctl.PROTOCOL=sha(PLAN)
D=OUT/'review'
PACK=OUT/'J30-recheck-review-compact.zip'


def decide(item):
    i,r=item
    cycle.check_time()
    x=load(NIGHT/'raw/external'/(r['key']+'.json.gz'),r['sha'])
    g=Game(initial_position())
    for m in x['moves'][:r['root']]:
        g.push(Move(*m))
    moves={a:jobs.search(a[0]+'-'+str(r['seed']),g.position,21194) for a in ('W','T1','U1')}
    require(moves['W']['move']==x['moves'][r['root']] and g.position.side==r['side'],'root control')
    write(OUT/'choices'/f'{i:04}.json',moves)
    return moves


def tasks(roots,moves,tag):
    todo=[]
    for i,r in enumerate(roots):
        change=[a for a in ('T1','U1') if moves[i][a]['move']!=moves[i]['W']['move']]
        if change:
            todo.extend((i,a,r,tag) for a in ['W',*change])
    return sorted(todo,key=lambda t:fingerprint([t[0],t[1],tag]))


def preflight():
    require(jobs.OUT==cycle.OUT==OUT and OUT!=CYCLE and cycle.OLD==NIGHT,'output')
    for folder in [NODES,CYCLE,NIGHT]:
        require(read(folder/'STATE.json')['status']=='COMPLETE','previous run')
        a=read(folder/'archive.json')
        require(sha(folder/a['name'])==a['sha256'],'previous zip')
    with zipfile.ZipFile(NIGHT/read(NIGHT/'archive.json')['name']) as z:
        require(z.read('matches/external.jsonl')==(NIGHT/'review/matches/external.jsonl').read_bytes(),'source')
    with zipfile.ZipFile(CYCLE/read(CYCLE/'archive.json')['name']) as z:
        spec=json.loads(z.read('freeze.json'))['models']
        first={x['family'] for x in map(json.loads,z.open('original.jsonl'))}
        require(z.read('run.py')==Path(cycle.__file__).read_bytes(),'worker')
    for a in 'WTU':
        for s in [2521,2522]:
            label=f'{a}-{s}'
            for v in spec['models'][label].values():
                require(sha(ROOT/v['path'])==v['sha256'],label)
    for v in [spec['library'],ctl.CFG['misty']]:
        require(sha(ROOT/v['path'])==v['sha256'],'binary')
    records=[x for x in verify.games(NIGHT/'review/matches/external.jsonl') if x['pair']=='W-Misty']
    require(len(records)==896 and first.isdisjoint({x['family'] for x in records}),'duplicate')
    candidates=verify.choose(records)
    p=OUT/'budget.json'
    if not p.exists():
        sec=1797981600-time.time()
        write(p,dict(seconds=sec,n=min(192,len(candidates)//16*16,int((sec-180)//(16*5.8))*16)))
    n=read(p)['n']
    if n<48:
        return None,records
    files=[PLAN,HERE/'run.py',HERE/'recheck_verify.py',HERE/'run.sh',Path(cycle.__file__),Path(cycle.verify.__file__)]
    seal=lock(OUT/'freeze.json',dict(roots=candidates[:n],n=n,models=spec,source=read(NIGHT/'archive.json'),
              budget=read(p),code={str(p.relative_to(ROOT)):sha(p) for p in files}))
    return seal,records


def pack(seal,records,todo):
    D.mkdir(exist_ok=True)
    write(D/'original.jsonl',''.join(json.dumps(x)+'\n' for x in records))
    with (D/'branches.jsonl').open('w') as f:
        for i,a,r,tag in todo:
            key=fingerprint([tag,i,a])
            x=load(OUT/'raw'/(key+'.gz'),read(OUT/'raw'/(key+'.json'))['sha'])
            g=verify.game(x)
            for j,t in enumerate(x.pop('turns'),16):
                p=g.positions[j]
                require(t['move']==g.moves[j].to_list(),'move')
                if p.side!=r['side']:
                    require(t['actor']=='Misty' and t['request_fen']==fen(p) and
                            parse_reply(t['response_lines'],p,ctl.CFG['misty']['limits'])['move']==t['move'],'misty')
                elif j>=r['root']:
                    require(t['actor']==cycle.student(a,j,r['root'])+'-'+str(r['seed']) and
                            t['pv'][0]==t['move'] and t['depth']>0 and 0<t['nodes']<=21194,'student')
            require(j+1==len(g.moves),'length')
            print(json.dumps(x),file=f)
    for p in [PLAN,OUT/'freeze.json',OUT/'root-moves.json',OUT/'events.jsonl',HERE/'run.py',
              HERE/'run.sh',Path(cycle.verify.__file__),Path(cycle.streams.__file__)]:
        shutil.copy(p,D)
    shutil.copy(HERE/'recheck_verify.py',D/'verify.py')
    shutil.copy(Path(cycle.__file__),D/'cycle_worker.py')
    shutil.copytree(CYCLE/'review/jungle_nnue',D/'jungle_nnue',dirs_exist_ok=True)
    z=verify.compute(D)
    write(D/'scores.json',z)
    report=['# 单步干预跨开局复查','',
            f"2026-12-23，共 {z['n']} 个不同开局，实际运行 {z['physical']} 条续局。选择原着时复用 W。仅反映 W 触发根的条件表现。"]
    for a,v in z['arms'].items():
        ci=v['vs_W']
        report.append(f"{a} 胜和负 {v['wdl']}，改变 {v['changed']} 次，相对 W {100*ci[0]:+.2f} [{100*ci[1]:+.2f}, {100*ci[2]:+.2f}] 个百分点。")
    ci=z['paired']
    report.append(f"T1 减 U1 为 {100*ci[0]:+.2f} [{100*ci[1]:+.2f}, {100*ci[2]:+.2f}] 个百分点。")
    report.append('用 Python 3.11+ 与 NumPy 在解压目录运行 python3 -B verify.py。')
    write(D/'00-START.md','\n\n'.join(report)+'\n')
    write(D/'SHA256SUMS',''.join(sha(p)+'  '+str(p.relative_to(D))+'\n' for p in sorted(D.rglob('*'))
                                 if p.is_file() and p.name!='SHA256SUMS'))
    temp=PACK.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(D.rglob('*')):
            if p.is_file():
                z.write(p,p.relative_to(D))
    checked=cycle.check_zip(temp)
    require(checked['passed'] and checked['roots']==seal['n'],'recheck')
    temp.replace(PACK)
    write(OUT/'verified.json',checked)
    write(OUT/'archive.json',dict(name=PACK.name,bytes=PACK.stat().st_size,sha256=sha(PACK)))
    shutil.copy(D/'00-START.md',OUT/'results.md')


def execute(_):
    ctl.tick('复查开局与时限',stage='F0',protocol='J30-recheck',deadline=1797983700,dispatch_until=1797981600)
    seal,records=preflight()
    if seal is None:
        ctl.tick('时间不足，未启动复查',OUT/'budget.json',status='SKIPPED')
        return
    tag=fingerprint(seal)
    roots=seal['roots']
    ctl.tick('同根比较首选着',stage='F1',freeze_sha256=sha(OUT/'freeze.json'),targets=dict(roots=len(roots)))
    cpus=hardware()['cores'][:8]
    deadline=time.monotonic()+1797981600-time.time()
    with ProcessPoolExecutor(len(cpus),mp_context=mp.get_context('spawn'),initializer=jobs.init,
            initargs=(seal['models'],cpus,deadline)) as pool:
        p=OUT/'root-moves.json'
        if not p.exists():
            write(p,list(pool.map(decide,enumerate(roots))))
        todo=tasks(roots,read(p),tag)
        ctl.tick('复现对照与首着干预',p,stage='F2',targets=dict(roots=len(roots),physical=len(todo)))
        for i in range(0,len(todo),32):
            ctl.check()
            block=list(pool.map(cycle.play,todo[i:i+32]))
            p=OUT/'blocks'/f'{i:04}.json'
            lock(p,block)
            ctl.s['complete'].update(physical=i+len(block))
            ctl.tick(f'已完成 {i+len(block)}/{len(todo)} 条实际续局',p)
    ctl.tick('逐局核验复查结果',stage='F3')
    pack(seal,records,todo)
    ctl.tick('复查结束，等待交接',OUT/'archive.json',status='COMPLETE')


if __name__=='__main__':
    if sys.argv[1]=='verify':
        require(sha(PACK)==read(OUT/'archive.json')['sha256'],'archive')
        print(cycle.check_zip(PACK))
    else:
        ctl.main(execute)
