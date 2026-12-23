"""Paired diagnostic only after both parent runs have passed archive checks."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from j28 import ctl

OLD=ctl.OUT
ROOT=ctl.ROOT
NIGHT=ROOT/'artifacts/runs/rl-j30-night/20261222-v1'
OUT=ctl.OUT=ROOT/'artifacts/runs/rl-j30-cycle/20261223-v1'
HERE=Path(__file__).resolve().parent
PLAN=ROOT/'docs/experiments/rl-j30-night/cycle-plan.md'
ctl.STATE,ctl.STOP=OUT/'STATE.json',OUT/'STOP'
ctl.CMD='bash scripts/j30_cycle/run.sh resume'
ctl.START=1797954451
ctl.CFG=dict(ctl.CFG,id='J30-cycle',active_seconds=1797983700-ctl.START,
             deadline=1797983700,no_new_games_after=1797981600-ctl.START)
ctl.PROTOCOL=ctl.sha(PLAN)
from jungle_nnue.c23 import jobs
from jungle_nnue.c23.control import require,read,write,sha,CFG
from jungle_nnue.c23.logic import Game,initial_position,Move,outcome,adjudicate,fingerprint
from jungle_nnue.engine.native_misty import Misty,parse_reply,fen
from jungle_nnue.j28.common import lock,load
from jungle_nnue.j28.dispatch import hardware
import streams
import cycle_verify as verify

D=OUT/'review'
PACK=OUT/'J30-cycle-review-compact.zip'


def preflight():
    require(OUT==jobs.OUT and OUT not in (OLD,NIGHT),'paths')
    for folder in (OLD,NIGHT):
        require(read(folder/'STATE.json')['status']=='COMPLETE','prior incomplete')
        doc=read(folder/'archive.json')
        require(sha(folder/doc['name'])==doc['sha256'],'prior archive')
    with zipfile.ZipFile(OLD/read(OLD/'archive.json')['name']) as z:
        for p in ['external.jsonl','models/T-2521/result.json','models/T-2522/result.json',
                  'models/U-2521/result.json','models/U-2522/result.json']:
            require(z.read(p)==(OLD/'review'/p).read_bytes(),p)
    with zipfile.ZipFile(NIGHT/read(NIGHT/'archive.json')['name']) as z:
        require(z.read('models.json')==(NIGHT/'models.json').read_bytes(),'night exports')
    spec=read(NIGHT/'models.json')
    for a in 'TU':
        for seed in [2521,2522]:
            label=f'{a}-{seed}'
            r=read(OLD/'review/models'/label/'result.json')
            spec['models'][label]=r['ref']
    for a in 'WTUER':
        for seed in [2521,2522]:
            label=f'{a}-{seed}'
            ref=spec['models'][label]
            path=(OLD/'models' if a in 'WTU' else NIGHT/'fit')/label
            r=read(path/'result.json')
            require(ref==r['ref'] and all(sha(ROOT/v['path'])==v['sha256'] for v in ref.values()),label)
            require(all(sha(path/'native'/k)==h for k,h in r['hashes'].items()),'native files')
    for v in [spec['library'],CFG['misty']]:
        require(sha(ROOT/v['path'])==v['sha256'],'binary')
    manifest=read(OLD/'manifest.json')['binding']
    for p,h in manifest['code'].items():
        require(sha(ROOT/p)==h,p)
    originals=[x for x in verify.games(OLD/'review/external.jsonl') if x['pair']=='W-Misty']
    require(len(originals)==1024,'source count')
    roots=verify.choose(originals)
    target=OUT/'budget.json'
    if not target.exists():
        now=time.time()
        size=min(192, int((1797981600-now-240)//(5.8*7*16))*16,len(roots)//16*16)
        require(size>=32,'time or roots insufficient')
        write(target,dict(time=now,n=size,eligible=len(roots)))
    n=read(target)['n']
    paths=[PLAN,HERE/'run.py',HERE/'run.sh',HERE/'cycle_verify.py']
    freeze=lock(OUT/'freeze.json',dict(roots=roots[:n],arms=list(verify.ARMS),models=spec,
            original=read(OLD/'archive.json'),night=read(NIGHT/'archive.json'),nodes=21194,misty=CFG['misty'],
            code={str(p.relative_to(ROOT)):sha(p) for p in paths},budget=read(target)))
    return freeze,originals


def check_time():
    if time.monotonic()>=jobs.deadline or ctl.STOP.exists():
        raise InterruptedError('worker stop')


def student(a,i,j):
    return a[0] if i==j or len(a)==1 else 'W'


def play(task):
    i,a,r,tag=task
    key=fingerprint([tag,i,a])
    p=OUT/'raw'/(key+'.gz')
    if p.exists() and p.with_suffix('.json').exists():
        h=read(p.with_suffix('.json'))['sha']
        require(sha(p)==h,'prior result')
        return key,h
    check_time()
    ref=load(OLD/'raw/external'/(r['key']+'.json.gz'),r['sha'])
    j=r['root']
    side=r['side']
    g=Game(initial_position())
    for xy in ref['moves'][:16]:
        g.push(Move(*xy))
    turns=[]
    err=OUT/'misty'/f'{key}-{time.time_ns()}.err'
    with Misty(ROOT/CFG['misty']['path'],err) as opp:
        while not (end:=adjudicate(g.position)):
            check_time()
            t=len(g.moves)
            pos=g.position
            if pos.side!=side:
                row=dict(opp.choose(pos,CFG['misty']['limits']),actor='Misty')
            elif t<j:
                row=dict(actor='prefix',move=ref['moves'][t])
            else:
                actor=student(a,t,j)+'-'+str(r['seed'])
                row=dict(jobs.search(actor,pos,21194),actor=actor)
            if t<j or a=='W':
                require(t<len(ref['moves']) and row['move']==ref['moves'][t],'prior response mismatch')
            turns.append(row)
            g.push(Move(*row['move']))
    x=dict(index=i,arm=a,key=key,side=side,end=end.to_dict(),result=outcome(end.winner,side),
           moves=''.join(chr(v+33) for m in g.moves for v in m.to_list()),move=g.moves[j].to_list())
    if a=='W':
        require(x['result']==ref['result'] and len(g.moves)==len(ref['moves']),'W replay')
    write(p,jobs.compress(dict(**x,turns=turns)))
    h=sha(p)
    write(p.with_suffix('.json'),dict(key=key,sha=h))
    return key,h


def run_matches(freeze):
    tag=fingerprint(freeze)
    cpus=hardware()['cores'][:8]
    roots=freeze['roots']
    deadline=time.monotonic()+1797981600-time.time()
    with ProcessPoolExecutor(len(cpus),mp_context=mp.get_context('spawn'),initializer=jobs.init,
            initargs=(freeze['models'],cpus,deadline)) as pool:
        for i in range(0,len(roots),8):
            ctl.check()
            tasks=[(k,a,roots[k],tag) for k in range(i,i+8) for a in verify.ARMS]
            tasks.sort(key=lambda x:fingerprint([tag,x[0],x[1]]))
            results=list(pool.map(play,tasks))
            p=OUT/'blocks'/f'{i:03}.json'
            lock(p,results)
            ctl.s['complete'].update(roots=i+8,continuations=(i+8)*7)
            ctl.tick(f'核对完毕 {i+8}/{len(roots)} 根',p)


def check_zip(path):
    with tempfile.TemporaryDirectory(dir=OUT) as t, zipfile.ZipFile(path) as z:
        require(z.testzip() is None,'CRC')
        z.extractall(t)
        return json.loads(subprocess.check_output([sys.executable,'-B','-I','-c',
             'import sys,runpy;sys.path.insert(0,".");runpy.run_path("verify.py",run_name="__main__")'],cwd=t))


def deliver(freeze,originals):
    D.mkdir(exist_ok=True)
    tag=fingerprint(freeze)
    with (D/'original.jsonl').open('w') as f:
        for x in originals:
            print(json.dumps(x,separators=(',',':')),file=f)
    receipts={k:h for p in (OUT/'blocks').glob('*.json') for k,h in read(p)}
    require(len(receipts)==len(freeze['roots'])*7,'block count')
    with (D/'branches.jsonl').open('w') as f:
        for i,r in enumerate(freeze['roots']):
            for a in verify.ARMS:
                k=fingerprint([tag,i,a])
                x=load(OUT/'raw'/(k+'.gz'),receipts[k])
                g=verify.game(x)
                for t,row in enumerate(x.pop('turns'),16):
                    pos=g.positions[t]
                    require(row['move']==g.moves[t].to_list(),'move')
                    if pos.side!=r['side']:
                        require(row['actor']=='Misty' and row['request_fen']==fen(pos) and
                                parse_reply(row['response_lines'],pos,CFG['misty']['limits'])['move']==row['move'],'Misty')
                    elif t>=r['root']:
                        require(row['actor']==student(a,t,r['root'])+'-'+str(r['seed']) and row['depth']>0
                                and row['move']==row['pv'][0] and 0<row['nodes']<=21194,'student')
                    else:
                        require(row['actor']=='prefix','prefix')
                require(t+1==len(g.moves),'turn count')
                print(json.dumps(dict(**x,sha=receipts[k]),separators=(',',':')),file=f)
    for p in ['freeze.json','budget.json','events.jsonl']:
        shutil.copy(OUT/p,D)
    for p in [PLAN,HERE/'run.py',HERE/'run.sh',Path(streams.__file__)]:
        shutil.copy(p,D)
    shutil.copy(HERE/'cycle_verify.py',D/'verify.py')
    shutil.copytree(NIGHT/'review/jungle_nnue',D/'jungle_nnue',dirs_exist_ok=True)
    result=verify.compute(D)
    write(D/'scores.json',result)
    write(D/'00-START.md',verify.report(result))
    write(D/'SHA256SUMS',''.join(sha(p)+'  '+str(p.relative_to(D))+'\n' for p in sorted(D.rglob('*'))
                                 if p.is_file() and p.name!='SHA256SUMS'))
    temp=PACK.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(D.rglob('*')):
            if p.is_file():
                z.write(p,p.relative_to(D))
    checked=check_zip(temp)
    require(checked['passed'] and checked['replayed']==result['total'],'verification')
    temp.replace(PACK)
    write(OUT/'verified.json',checked)
    write(OUT/'archive.json',dict(name=PACK.name,sha256=sha(PACK),bytes=PACK.stat().st_size))
    shutil.copy(D/'00-START.md',OUT/'results.md')
    ctl.tick('续局复核完成，正式模型不变',OUT/'archive.json',status='COMPLETE')


def execute(_):
    ctl.tick('独立续局预检',stage='D0',protocol='J30-cycle',deadline=CFG['deadline'],dispatch_until=1797981600)
    freeze,originals=preflight()
    ctl.tick('配对循环根续局',stage='D1',freeze_sha256=sha(OUT/'freeze.json'),
             targets=dict(roots=len(freeze['roots']),continuations=len(freeze['roots'])*7))
    run_matches(freeze)
    ctl.tick('逐手重放校验',stage='D2')
    deliver(freeze,originals)


if __name__=='__main__':
    if sys.argv[1]=='verify':
        require(sha(PACK)==read(OUT/'archive.json')['sha256'],'archive')
        print(check_zip(PACK))
    else:
        ctl.main(execute)
