"""Isolated J30 follow-up. Configure paths before importing any experiment workers."""
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from j28 import ctl

OLD = ctl.OUT
ROOT = ctl.ROOT
HERE = Path(__file__).resolve().parent
PLAN = ROOT / 'docs/experiments/rl-j30-night/plan.md'
OUT = ctl.OUT = ROOT / 'artifacts/runs/rl-j30-night/20261222-v1'
ctl.STATE, ctl.STOP = OUT / 'STATE.json', OUT / 'STOP'
ctl.CMD = 'bash scripts/j30_night/run.sh resume'
ctl.START = 1797954451
LIMIT = 1797981600 - ctl.START
ctl.CFG = dict(ctl.CFG, id='J30-night-v1', deadline=1797983700,
               active_seconds=1797983700-ctl.START, no_new_games_after=LIMIT)
ctl.PROTOCOL = ctl.sha(PLAN)

from jungle_nnue.c23 import jobs, data
from jungle_nnue.c23.control import read, write, require, sha, CFG
from jungle_nnue.c23.logic import fingerprint, order, family, Move, initial_position, position_hash, probability, zscore
from jungle_nnue.engine.rules import _play_legal
from jungle_nnue.j28.common import lock, load, saved, earlier, C25, SEEDS
from jungle_nnue.j28.dispatch import matches, blocks
from jungle_nnue.j28.learn import store
from jungle_nnue.j28.review import games
from jungle_nnue.c24 import match
from streams import expand
import night_verify as verify

PACK = OUT / 'J30-night-review-compact.zip'
D = OUT / 'review'
WPT = {2521:'a9c4eb93fd35b9d067e10496f8018b9d2756904315aa1f57be1ef73b64f94d20',
       2522:'c5737d386ab15512b152a7c5e0da6d608ab86806601c5026e695d45359110563'}


def binding():
    import numpy
    import torch
    from jungle_nnue.c23 import fit
    from jungle_nnue.j28 import review
    require(OUT == jobs.OUT == match.OUT == fit.OUT == review.OUT and OUT != OLD, 'paths')
    require(read(OLD/'STATE.json')['status'] == 'COMPLETE', 'J28 has not finished')
    a = read(OLD/'archive.json')
    require(sha(OLD/a['name']) == a['sha256'], 'J28 archive')
    with zipfile.ZipFile(OLD/a['name']) as z:
        for name in ('decision.json','manifest.json','freeze.json','protocol.json','scores.json'):
            require(z.read(name) == (OLD/'review'/name).read_bytes(), name)
        require(json.loads(z.read('verification.json')) == read(OLD/'verified.json'), 'previous replay')
        for line in z.read('SHA256SUMS').decode().splitlines():
            h,name = line.split('  ',1)
            if name.startswith(('models/','fit/W-')) or name=='train.jsonl':
                require(sha(OLD/'review'/name)==h,'J28 evidence '+name)
    b = read(OLD/'review/manifest.json')['binding']
    for path, h in b['code'].items():
        require(sha(ROOT/path) == h, path)
    for k,v in read(OLD/'review/freeze.json')['inputs'].items():
        require(sha(OLD/k) == v, k)
    require(fit.DEVICE == 'cuda' and torch.cuda.get_device_name()==b['gpu'], 'device')
    require(torch.__version__ == b['torch'] and numpy.__version__ == b['numpy'], 'runtime')
    for v in [CFG['misty'], CFG['library']]:
        require(sha(ROOT/v['path'])==v['sha256'], 'binary')
    require(sha(C25/'dev.gz') == CFG['dev'], 'dev')
    for seed,h in WPT.items():
        require(sha(OLD/f'fit/W-{seed}/step-4096.pt') == h, 'W checkpoint')
    mode = 'confirm' if read(OLD/'review/decision.json')['confirm'] else 'scale'
    paths = [PLAN, *sorted(HERE.glob('*.py')), HERE/'run.sh']
    return dict(mode=mode, protocol=ctl.PROTOCOL, runtime=CFG, j28_archive=a,
                original_manifest=sha(OLD/'manifest.json'), base_checkpoints=WPT,
                j28_freeze=sha(OLD/'freeze.json'), code={str(p.relative_to(ROOT)):sha(p) for p in paths},
                gpu=b['gpu'], torch=b['torch'], numpy=b['numpy'], python=sys.version,
                dispatch_until=ctl.START+LIMIT, deadline=CFG['deadline'])


def new_book():
    stamp = OUT/'history-audit.json'
    if stamp.exists():
        return load(OUT/'book.gz',read(stamp)['book'])['queues']
    for stem in ['history','prior','prior24','prior25','prior26']:
        for suffix in ['.json','.gz']:
            name = stem + suffix
            write(OUT/name,(OLD/name).read_bytes())
    h = earlier()
    for group in jobs.get(OLD/'queues.gz')['queues'].values():
        for row in group:
            h.update(row['keys'])
    count = len(h)
    from jungle_nnue.c23.history import blocked
    h.update(blocked())
    files = sorted((OLD/'raw').glob('*/*.json.gz'))
    ledger = []
    for i,p in enumerate(files):
        if i%1000==0:
            ctl.check()
            ctl.tick(f'核对历史开局与轨迹 {i}/{len(files)}')
        r = read(p.with_suffix('.receipt'))
        x = load(p,r['sha'])
        require(x['key']==r['key'] and p.name==x['key']+'.json.gz','prior record')
        ledger.append([x['key'],r['sha']])
        pos = initial_position()
        for j,xy in enumerate(x['moves'],1):
            pos = _play_legal(pos, Move(*xy))
            if j>=9:
                h.add(family(pos))
    history = OUT/'protected.bin'
    with history.open('wb') as stream:
        for k in h:
            stream.write(bytes.fromhex(k))
    book = data.queues(150000000,[('external',1,256),('main',2,96)],h)
    digest = saved(OUT/'book.gz',book)
    write(stamp,dict(book=digest,prior_plus_reserved=count,j28_records=len(files),
                     trajectories=fingerprint(ledger),protected=len(h),protected_sha=sha(history),rejections=len(book['rejected'])))
    return book['queues']


def write_source(path, records):
    text = ''.join(json.dumps(x, separators=(',', ':')) + '\n' for x in records)
    require(list(map(json.loads, text.splitlines())) == records, 'source JSONL round trip')
    write(path, text)


def sample_sets(seed):
    name = 'W-'+str(seed)
    p = OLD/'samples'/(name+'.gz')
    cfg = read(OLD/'review/fit'/name/'config.json')
    rows = load(p,cfg['index'])
    require(len(rows)==65536 and fingerprint(cfg)==read(OLD/'review/models'/name/'result.json')['key'],'W data')
    extra = []
    source = []
    ledger = read(OLD/'admission.json')
    good = [x for x in ledger['ledger'] if x['accepted']]
    require([x['family'] for x in good]==ledger['accepted'] and len(good)==4096,'families')
    for i,x in enumerate(good):
        if i%256==0:
            ctl.check()
        f = x['family']
        group = load(OLD/'groups'/f'{f}-{seed}.gz',x['groups'][SEEDS.index(seed)])
        pool = group['rows']
        require(pool[:16]==rows[i*16:i*16+16] and group['raw']==x['keys'][SEEDS.index(seed)],'W prefix')
        batch = expand(pool,32)
        raw = load(OLD/'raw/train'/(group['raw']+'.json.gz'),x['hashes'][SEEDS.index(seed)])
        require(raw['family']==f and raw['seed']==seed and raw['end'] and raw['key']==group['raw'],'source')
        labels = []
        for r in batch:
            pos = verify.Position.from_dict(r['state'])
            t = raw['turns'][r['ply']-16]
            require(pos.ply==r['ply'] and t['side']==pos.side and r['family']==f and
                    position_hash(pos)==r['id'] and probability(t['v'],t['kind'])==r['q'] and
                    zscore(pos.side,raw['end']['winner'])==r['z'],'training labels')
            labels.append([r['ply'],t['v'],t['kind'],t['nodes'],t['depth']])
        source.append(dict(family=f,seed=seed,sha=x['hashes'][SEEDS.index(seed)],
                           moves=''.join(chr(i+33) for m in raw['moves'] for i in m),
                           end=raw['end'],labels=labels))
        extra.extend(batch[16:])
    write_source(OUT/f'source-{seed}.jsonl',source)
    old_ids = {r['id'] for r in rows}
    new_ids = {r['id'] for r in extra}
    for a,seq in [('R',rows),('E',extra)]:
        require(len(seq)==65536 and len({r['family'] for r in seq})==4096,'exposure')
        store(f'{a}-{seed}',seq)
    lock(OUT/f'coverage-{seed}.json',dict(old=len(old_ids),additional=len(new_ids-old_ids),
                                         overlap=sum(r['id'] in old_ids for r in extra),total=len(old_ids|new_ids)))


def train(arm, seed):
    import torch
    from jungle_nnue.c23 import fit
    name = f'{arm}-{seed}'
    root = OUT/'fit'/name
    root.mkdir(parents=True,exist_ok=True)
    parent = OLD/'fit'/f'W-{seed}'
    w = read(OLD/'review/models'/f'W-{seed}'/'result.json')
    ids = order(65536,seed+100000)
    index = read(OUT/'samples'/(name+'.json'))['sha']
    cfg = lock(root/'config.json',dict(arm=arm,seed=seed,start=4096,stop=8192,optimizer=fit.OPT,
               initial=w['weights'],checkpoint=WPT[seed],batch=16,lam=.5,power=2.5,order=fingerprint(ids),
               sha=index,freeze=sha(OUT/'freeze.json')))
    key = fingerprint(cfg)
    if not (root/'result.json').exists():
        ctl.tick('恢复 W 权重和优化器 '+name, pending_job=name)
        m,opt = fit.start(fit.baseline(),seed)
        state = fit.restore(parent/'step-4096.pt',w['key'],m,opt)
        require(state['step']==4096 and fit.weight_hash(m)==w['weights'],'parent')
        require(all(int(v['step'])==4096 for v in opt.state.values()) and len(opt.state)>0,'Adam step')
        del state
        steps = sorted(root.glob('step-*.json'))
        start,trace,metrics,examples = 4096,[],{},[]
        if steps:
            state = fit.restore(steps[-1].with_suffix('.pt'),key,m,opt)
            start,trace,metrics,examples = (state[k] for k in ['step','trace','metrics','examples'])
        rows = load(OUT/'samples'/(name+'.gz'),index)
        tensors = fit.tensors(rows)
        dev = jobs.get(C25/'dev.gz')
        dt = fit.tensors(dev)
        if not metrics:
            metrics['4096'] = fit.dev_metrics(m,dt,dev)
        began = time.monotonic()
        for i in range(start,8192):
            ctl.check()
            j=(i-4096)*16
            idx=ids[j:j+16]
            if j==0:
                with torch.no_grad():
                    pred=m(*(x[idx] for x in tensors[:3])).softmax(1).tolist()
                for p,k in zip(pred,idx):
                    r=rows[k]
                    examples.append(dict(id=r['id'],q=r['q'],z=r['z'],p=p,
                         loss=abs(p[0]+.5*p[2]-(r['q']+r['z'])/2)**2.5))
            vals=fit.update(m,opt,tensors,idx,.5)
            if not j:
                require(abs(sum(t['loss'] for t in examples)/16-vals[0])<1e-6,'first loss')
                examples[0]['batch_loss']=vals[0]
            if (i+1)%64==0:
                trace.append([i+1,*vals,time.monotonic()-began])
            if (i+1)%512==0:
                metrics[str(i+1)]=fit.dev_metrics(m,dt,dev)
                p=fit.save(root,key,m,opt,i+1,trace,metrics,examples)
                ctl.tick(f'{name} 完成 {i+1}/8192 步',p)
        require(all(int(v['step'])==8192 for v in opt.state.values()),'optimizer continuity')
        write(root/'curve.json',dict(trace=trace,metrics=metrics))
        w2=fit.weight_hash(m)
        export=fit.export(root,m,dev,dict(arm=arm,seed=seed,step=8192,weights_sha256=w2,binding=key))
        write(root/'result.json',dict(**export,key=key,weights=w2,step=8192,first=examples))
    r=read(root/'result.json')
    require(r['key']==key and r['step']==8192 and r['probes']>=262 and r['errors'][0]<1e-5
            and max(r['errors'][1:])<1e-12,'export')
    require(all(sha(root/'native'/k)==h for k,h in r['hashes'].items()),'native model')
    for p in root.glob('step-*.json'):
        require(read(p)['key']==key and read(p)['sha256']==sha(p.with_suffix('.pt')),'checkpoint')
    ctl.s['complete']['exports']=len(list((OUT/'fit').glob('*/result.json')))
    ctl.tick('导出核对完成 '+name,root/'result.json')
    return r['ref']


def roster(mode):
    model = jobs.native_spec()
    for seed in SEEDS:
        for arm in (['W','B1','B6'] if mode=='scale' else ['W','B1','B6','T','U']):
            name = f'{arm}-{seed}'
            result = read(OLD/'review/models'/name/'result.json')
            require(result == read(OLD/'models'/name/'result.json'), 'parent result')
            require(all(sha(OLD/'models'/name/'native'/k)==h for k,h in result['hashes'].items()), name)
            model['models'][name] = result['ref']
        if mode=='scale':
            if not (OUT/f'coverage-{seed}.json').exists():
                ctl.tick(f'核对同盘新旧样本 {seed}')
                sample_sets(seed)
            for arm in 'RE':
                model['models'][f'{arm}-{seed}'] = train(arm,seed)
                gc.collect()
    for ref in model['models'].values():
        for v in ref.values():
            require(sha(ROOT/v['path'])==v['sha256'], 'model file')
    return lock(OUT/'models.json',model)


def plan(mode, seconds):
    for n in (256,224,192,160,128,96,64):
        m=min(96,n//2)
        estimate=(n*18*4.5 + m*12*1.1)*1.1
        if estimate<=seconds:
            return dict(mode=mode,n=n,m=m,seconds=seconds,estimate=estimate,total=n*18+m*12)
    raise InterruptedError('insufficient budget')


def schedule(book,b):
    a,c=('E','R') if b['mode']=='scale' else ('T','U')
    rows=book['external'][:b['n']]
    return dict(external=(rows,21194,[k+'-Misty' for k in [a,c,'W','H0']]),
                main=(book['main'][:b['m']],3072,[a+'-'+c,a+'-W',c+'-W']),
                bridgeexternal=(rows[:b['n']//2],21194,['B6-Misty','B1-Misty']))


def clean_check(path):
    with tempfile.TemporaryDirectory(dir=OUT) as t, zipfile.ZipFile(path) as z:
        require(z.testzip() is None,'CRC')
        z.extractall(t)
        return json.loads(subprocess.check_output([sys.executable,'-B','-I','-c',
            'import sys,runpy;sys.path.insert(0,".");runpy.run_path("verify.py",run_name="__main__")'],cwd=t))


def audit(table,tag,mode):
    check = OUT/'history-audit.json'
    history = OUT/'protected.bin'
    require(sha(history)==read(check)['protected_sha'],'history check')
    protected=set()
    with history.open('rb') as stream:
        while chunk:=stream.read(32):
            protected.add(chunk.hex())
    for tier,(rows,_,_) in table.items():
        if tier!='bridgeexternal':
            for r in rows:
                require(not protected.intersection(r['keys']),'opening collision')
                protected.update(r['keys'])
    dest = D/'matches'
    dest.mkdir(parents=True,exist_ok=True)
    games(table,tag,dest,protected)
    del protected
    for p in OUT.glob('*.json'):
        if p.name not in ('STATE.json','archive.json','verified.json'):
            shutil.copy(p,D)
    shutil.copy(PLAN,D/'plan.md')
    for p in [HERE/'run.py',HERE/'run.sh',HERE/'night_verify.py',ROOT/'scripts/j28.py']:
        shutil.copy(p,D)
    shutil.copy(HERE/'night_verify.py',D/'verify.py')
    for path in ['','engine','c23','c26']:
        dest=D/'jungle_nnue'/path
        dest.mkdir(parents=True,exist_ok=True)
        (dest/'__init__.py').touch()
    for path in ('captures.py','c23/logic.py','engine/rules.py','engine/game.py','c26/cycles.py'):
        shutil.copy(ROOT/'src/jungle_nnue'/path,D/'jungle_nnue'/path)
    if mode=='scale':
        for seed in SEEDS:
            shutil.copy(OUT/f'source-{seed}.jsonl',D)
            for a in 'RE':
                name=f'{a}-{seed}'
                dest=D/name
                dest.mkdir(exist_ok=True)
                root=OUT/'fit'/name
                for p in root.glob('*.json'):
                    if p.name!='portable.json':
                        shutil.copy(p,dest)
                rows=load(OUT/'samples'/(name+'.gz'),read(root/'config.json')['sha'])
                with (dest/'slots.jsonl').open('w') as f:
                    for r in rows:
                        print(json.dumps([r[k] for k in ['family','ply','id','q','z']],separators=(',',':')),file=f)
                del rows
    shutil.copy(OUT/'events.jsonl',D/'events-before-verification.jsonl')
    ctl.tick('从完整棋谱独立重放并统计')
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
    ctl.tick('解压并核对全赛程、样本与统计')
    checked=clean_check(temp)
    require(checked['total']==result['total'] and checked['passed'],'zip verification')
    temp.replace(PACK)
    write(OUT/'verified.json',checked)
    write(OUT/'archive.json',dict(name=PACK.name,bytes=PACK.stat().st_size,sha256=sha(PACK)))
    shutil.copy(D/'00-START.md',OUT/'results.md')
    ctl.tick('夜间实验复算完成，保留 H0',OUT/'archive.json',status='COMPLETE',pending_job=None)


def execute(_):
    ctl.tick('核验 J28 独立复算、代码和输入',stage='N0',protocol='J30-night-v1',
             deadline=CFG['deadline'],dispatch_until=ctl.START+LIMIT)
    manifest=lock(OUT/'manifest.json',binding())
    mode=manifest['mode']
    ctl.tick('冻结历史排重与新开局',stage='N1',profile=mode)
    book=new_book()
    lock(OUT/'freeze.json',dict(manifest=sha(OUT/'manifest.json'),book=sha(OUT/'book.gz'),
                                 history=sha(OUT/'history-audit.json')))
    ctl.tick('核验并准备比赛模型',stage='N2',freeze_sha256=sha(OUT/'freeze.json'))
    model=roster(mode)
    p=OUT/'budget.json'
    if not p.exists():
        write(p,plan(mode,LIMIT-ctl.elapsed()))
    b=read(p)
    require(plan(mode,b['seconds'])==b,'budget')
    table=schedule(book,b)
    sched={k:dict(rows=v[0],nodes=v[1],pairs=v[2]) for k,v in table.items()}
    lock(OUT/'schedule.json',sched)
    seal=lock(OUT/'match-freeze.json',{k:sha(OUT/k) for k in
                                      ('models.json','budget.json','schedule.json','freeze.json')})
    tag=fingerprint(seal)
    ctl.tick('开始冻结赛程',stage='N3',targets=dict(external=b['n']*14,main=b['m']*12,
             bridgeexternal=b['n']*4,total=b['total']))
    policy=dict(external=dict(n=8,rolling=False),main=dict(n=12,rolling=True))
    matches(table,model,LIMIT,tag,policy)
    ctl.tick('核查每步搜索、落子与终局',stage='N4',pending_job=None)
    require(json.loads(json.dumps(binding()))==manifest,'changed inputs')
    audit(table,tag,mode)


if __name__=='__main__':
    if sys.argv[1]=='verify':
        require(sha(PACK)==read(OUT/'archive.json')['sha256'],'archive')
        print(clean_check(PACK))
    else:
        ctl.main(execute)
