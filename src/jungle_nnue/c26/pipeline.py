"""One frozen pipeline. Dispatch only after both parent continuations reproduce."""
import subprocess
from ..c23 import control as ctl,jobs
from ..c23.control import OUT,ROOT,CFG,read,write,sha,require
from ..c23.logic import fingerprint
from ..c24.pipeline import preflight
from ..c24.match import schedule,vs_misty
from .inputs import identity,immutable,audit,openings,restore_parent,TIERS,SOURCE


def train(freeze):
    from ..c23 import fit
    lock=read(OUT/'manifest.json')['binding']['inputs']
    spec=fit.train(freeze,lock,groups=[('A',),('B',)],parent=restore_parent,indexer=lambda a,s:f'self-{s}')
    for s in CFG['seeds']:
        ref=CFG['sources'][str(s)]
        spec['models'][f'Mix-{s}']=CFG['references'][f'Mix-{s}']
        for arm in ('A','B'):
            folder=OUT/'fit'/f'{arm}-{s}'
            config=read(folder/'config.json')
            result=read(folder/'result.json')
            require(config['initial']==ref['initial'] and config['index']==ref['index'] and
                    config['shuffle']==ref['shuffle'] and result['key']==fingerprint(config),'inputs')
            require(arm!='A' or result['weights']==ref['A_weights'],'reproduction')
            require(len(result['metrics'])==5 and result['probes']>=262,'probes')
            for k,h in result['hashes'].items():
                require(sha(folder/'native'/k)==h,'export')
            for i in range(64,1025,64):
                p=folder/f'step-{i:04}.pt'
                require(sha(p)==read(p.with_suffix('.json'))['sha256'],'checkpoint')
    immutable(OUT/'roster.json',spec)
    return spec


def play(job):
    p=jobs.path(job)
    receipt=p.with_suffix('.sha')
    if receipt.exists():
        require(p.exists() and sha(p)==receipt.read_text(),'game changed')
    fn=vs_misty if job['stage']=='external' else jobs.play
    h=fn(job)
    if h:
        write(receipt,h)
    return h


def run_games(book,spec,tag):
    (OUT/'misty').mkdir(exist_ok=True)
    count=blocks=0
    for tier in TIERS:
        workers=jobs.Workers(spec,play,8 if tier=='external' else 10)
        try:
            for i,work in enumerate(schedule(book,tier,tag)):
                ctl.check()
                p=OUT/'blocks'/f'{tier}-{i:02}.json'
                keys=[j['key'] for j in work]
                require(len(set(keys))==len(work)==(224 if tier=='external' else 64),'pair count')
                ctl.tick(f'{tier} 第 {i+1} 批',pending_job=p.stem,stage='S3')
                hashes=[sha(jobs.path(j)) for j in work] if p.exists() else workers.batch(work)
                immutable(p,dict(keys=keys,hashes=hashes,freeze=tag))
                count+=len(work)
                blocks+=1
                ctl.s['complete'].update(matches=count,paired_blocks=blocks)
                ctl.tick(f'{tier} 已完成 {i+1} 批',p)
        finally:
            workers.close()
    require(count==ctl.s['targets']['games'],'incomplete')


def execute():
    ctl.tick('核对原始输入及 CUDA 环境',stage='S0')
    binding=identity()
    manifest=OUT/'manifest.json'
    if not manifest.exists():
        require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty tree')
        write(manifest,dict(binding=binding,revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    require(read(manifest)['binding']==binding,'identity changed')
    write(OUT/'protocol.json',(SOURCE/'protocol.json').read_bytes())
    if not (OUT/'preflight.json').exists():
        write(OUT/'preflight.json',preflight())
    ctl.tick('重放采集棋谱，核对样本和目标',OUT/'preflight.json',stage='S1')
    if not (OUT/'audit.json').exists():
        write(OUT/'audit.json',audit())
    ctl.s['complete'].update(train_families=1024,dev_families=128)
    ctl.tick('历史排重及一次性选档',OUT/'audit.json')
    n,book=openings()
    files=['manifest.json','protocol.json','preflight.json','audit.json','timing.json','schedule.json',
           'queues.gz','history.json','prior.json','prior24.json','prior25.json']
    frozen=dict(profile=dict(train=1024,external=n,internal=128),training=dict(device='cuda'),
                digests={k:sha(OUT/k) for k in files},deadline=CFG['deadline'],first_start=ctl.START)
    fp=OUT/'freeze.json'
    immutable(fp,frozen)
    tag=sha(fp)
    require(ctl.s['freeze_sha256'] in (None,tag),'freeze')
    ctl.tick('先复现 A，再训练 B',fp,stage='S2',profile={384:'L',256:'M',128:'S',0:'training'}[n],
             freeze_sha256=tag,targets=dict(exports=4,games=14*n+1024 if n else 0))
    spec=train(frozen)
    if not n:
        raise InterruptedError('budget')
    ctl.tick('新开局换色赛',OUT/'roster.json',stage='S3')
    run_games(book,spec,tag)
    ctl.tick('独立复盘、配对统计与循环诊断',stage='S4',pending_job=None)
    from .review import deliver
    require(identity()==binding,'input changed')
    deliver(book,tag)


def run(mode):
    try:
        execute()
    except Exception as exc:
        if isinstance(exc,InterruptedError) and ctl.STOP.exists():
            raise
        from .review import partial
        partial('INCOMPLETE' if isinstance(exc,InterruptedError) else 'BLOCKED',str(exc))
        if not isinstance(exc,InterruptedError):
            raise
