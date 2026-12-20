"""C23 stage controller; the model registry lives only below this run."""
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from . import control as ctl
from .control import ROOT,KIT,OUT,CFG,PROTOCOL,sha,read,require,write
from .jobs import Workers,cores,native_spec,engine,get,compress,task,path
from .logic import fingerprint,opening,initial_position,adjudicate
from .data import queues,pilot,collect
from .match import matches

DOC=ROOT/'docs/experiments/rl-c23'


def binding():
    spec=native_spec()
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=KIT,check=True)
    p=ROOT/spec['models']['H0']['source']['path']
    files=[p.parent/'checkpoint.pt',ROOT/'scripts/c23.sh']
    for d,pat in [('src/jungle_nnue','*.py'),('engine/native','*.cpp'),('engine/native','*.h')]:
        files.extend(sorted((ROOT/d).rglob(pat)))
    return dict(spec=spec,protocol=PROTOCOL,kit=sha(KIT/'SHA256SUMS'),history=sha(OUT/'history.json'),
                code={str(p.relative_to(ROOT)):sha(p) for p in files},runtime=sys.version)


def once(name,fn):
    p=OUT/name
    if not p.exists():
        value=fn()
        write(p,value)
    return read(p)


def smoke():
    from . import cases,fit
    cases.test()
    subprocess.run([sys.executable,'-B',str(KIT/'paired_score.py'),'--selftest'],check=True)
    e=engine(native_spec(),'H0')
    r=e.search(initial_position(),max_nodes=8192)
    require(r.to_dict()['root_restored'] and r.value==r.iterations[-1]['value'],'search')
    den=next(cases.fixtures())[1].positions[0]
    z=e.search(den,max_nodes=8192)
    require(z.stop_reason=='proven_win' and z.value==9999 and z.move.target==3,'mate')
    q=opening(90100000)
    row=dict(id='90100000',moves=[m.to_list() for m in q.moves])
    j=task(row,'smoke',3072,PROTOCOL)
    workers=Workers(native_spec())
    try:
        h=workers.batch([j])
        require(h==workers.batch([j]) and len(h)==1,'recovery')
        require(get(path(j))['key']==j['key'],'checksum')
    finally:
        workers.close()
    return dict(**fit.smoke(),identity=e.identity,replay=h,den=z.to_dict(),sample=r.to_dict())


def freeze(timing,smoke,book):
    now=ctl.elapsed()
    costs={}
    for profile in CFG['profiles']+[dict(CFG['profiles'][-1],id='S-core')]:
        n=profile['match']*(12 if profile['id']=='S-core' else 20)
        seconds=1.3*((profile['train']+profile['dev'])*timing['c']+
                     8*(profile['train']*smoke['u']+smoke['f'])+n*timing['g'])
        costs[profile['id']]=seconds
        if seconds<=41400-now:
            break
    return dict(profile=profile,budget=costs,elapsed=now,fits=seconds<=41400-now,pilot=timing,
          u=smoke['u'],f=smoke['f'],manifest=sha(OUT/'manifest.json'),book=sha(OUT/'queues.gz'),
          protocol=CFG,admission='9..16 canonical C22, historical root and pilot protection, dev before train',
          ordering='ascending seed and slot sha256, seed-local python shuffle, task key hash per block',
          training=dict(device=smoke['device'],optimizer=smoke['adam'],precision='FP32',epochs=1),
          tolerance=dict(fp32=1e-5,native=1e-12,incremental=1e-12),
          rules='scoring0/DRAW/NONE 400/200',engine='simd-v23 hash.so full window',workers=cores(),
          sampling='logic.py flags and slots; first mirror-normalized same-side root; preserve every quiet slot',
          schedule='must x 16 families then secondary then gated standard')


def run(mode):
    from .history import prepare
    prepare()
    identity=binding()
    def manifest():
        diff=subprocess.check_output(['git','diff','HEAD'])
        write(OUT/'changes.patch',diff)
        return dict(binding=identity,revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    diff=sha(OUT/'changes.patch'),status=subprocess.check_output(['git','status','--short'],text=True),
                    cpu=platform.platform(),cpus=cores(),started=ctl.START,run=OUT.name)
    prev=once('manifest.json',manifest)
    require(prev['binding']==identity,'source/runtime changed')
    ctl.tick('预检规则、续训和部署',stage='S0')
    checks=once('preflight.json',smoke)
    if mode=='preflight':
        return ctl.tick('预跑冻结',OUT/'preflight.json',status='PAUSED')
    ctl.tick('生成隔离队列，计时定档',OUT/'preflight.json',stage='S1')
    q=OUT/'queues.gz'
    if not q.exists():
        write(q,compress(queues()))
    book=get(q)['queues']
    if not (OUT/'pilot.json').exists():
        workers=Workers(native_spec())
        try:
            once('pilot.json',lambda:pilot(workers,book))
        finally:
            workers.close()
    timing=read(OUT/'pilot.json')
    frozen=once('freeze.json',lambda:freeze(timing,checks,book))
    fp=OUT/'freeze.json'
    fp.chmod(0o444)
    require(frozen['book']==sha(q) and frozen['manifest']==sha(OUT/'manifest.json') and
            ctl.s['freeze_sha256'] in (None,sha(fp)),'freeze changed')
    prof=frozen['profile']
    ctl.tick('按冻结顺序生成自对弈',fp,profile=prof['id'],freeze_sha256=sha(fp),targets=prof,stage='S2')
    if mode=='pilot':
        return ctl.tick(status='PAUSED')
    workers=Workers(native_spec())
    try:
        lock=collect(workers,book,frozen)
    finally:
        workers.close()
    ctl.tick('训练八份末点并逐份核验',OUT/'indices.json',stage='S3')
    if mode=='collect':
        return ctl.tick(status='PAUSED')
    from .fit import train
    spec=train(frozen,lock)
    ctl.tick('按冻结批次换色比赛',OUT/'models.json',stage='S4')
    if mode=='train':
        return ctl.tick(status='PAUSED')
    workers=Workers(spec)
    try:
        matches(workers,book,frozen)
    finally:
        workers.close()
    ctl.tick('独立复算与归档',OUT/'matches.json',stage='S5')
    if mode=='match':
        return ctl.tick(status='PAUSED')
    from .review import deliver
    deliver()
