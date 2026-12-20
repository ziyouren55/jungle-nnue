"""C24: bind immutable inputs, collect, train, evaluate and audit."""
import gzip
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
from ..c23 import control as ctl, jobs, data, cases
from ..c23.control import ROOT,KIT,CFG,OUT,PROTOCOL,read,write,require,sha
from ..c23.logic import family,initial_position,Move,fingerprint
from ..engine.rules import _play_legal
from . import match
from ..engine.native_misty import Misty

OLD=ROOT/'artifacts/runs/rl-c23/20261220-v1'
ARCHIVE=OLD/'C23-review-compact-20261220.zip'


def old_keys(archive=ARCHIVE,stem='prior',tiers=('collection','main','standard')):
    """Read only opening/trajectory positions to extend exclusions."""
    cache=OUT/(stem+'.gz')
    stamp=OUT/(stem+'.json')
    if not stamp.exists():
        keys=set()
        def include(ms):
            p=initial_position()
            for i,xy in enumerate(ms,1):
                p=_play_legal(p,Move(*xy))
                if i>8:
                    keys.add(bytes.fromhex(family(p)))
        def decode(text):
            return ((ord(a)-33,ord(b)-33) for a,b in zip(text[::2],text[1::2],strict=True))
        with zipfile.ZipFile(archive) as z:
            for group in json.loads(z.read('openings.json')).values():
                for _,text in group:
                    include(decode(text))
            for name in tiers:
                with z.open(name+'.jsonl') as stream:
                    for i,line in enumerate(stream):
                        if i%256==0:
                            ctl.check()
                        include(decode(json.loads(line)['moves']))
        for kind in (('pilot','timing','highpilot','smoke') if archive==ARCHIVE else ()):
            for p in sorted((OLD/'raw'/kind).glob('*.gz')):
                include(jobs.get(p)['moves'])
        write(cache,gzip.compress(b''.join(sorted(keys)),compresslevel=1,mtime=0))
        write(stamp,dict(count=len(keys),sha256=sha(cache),source=sha(archive)))
        del keys
    require(sha(cache)==read(stamp)['sha256'],'prior cache')
    raw=gzip.decompress(cache.read_bytes())
    return {raw[i:i+32].hex() for i in range(0,len(raw),32)}


def preflight():
    from ..c23 import fit
    cases.test()
    e=jobs.engine(jobs.native_spec(),'H0')
    test=next(cases.fixtures())[1].positions[0]
    r=e.search(test,max_nodes=8192)
    require(r.value==9999 and r.move.target==3,'root perspective')
    m=CFG['misty']
    replies=[]
    for i in range(2):
        with Misty(ROOT/m['path'],OUT/('check-'+str(ctl.time.time_ns())+'.err')) as opp:
            t=opp.choose(initial_position(),m['limits'])
            replies.append((t['move'],t['nodes']))
    require(replies[0]==replies[1] and 200001<=t['nodes']<=200050,'Misty nodes')
    return dict(**fit.smoke(),identity=e.identity,misty=replies)


def binding():
    require(sha(ARCHIVE)==CFG['prior'] and sha(ROOT/CFG['misty']['path'])==CFG['misty']['sha256'],'inputs')
    spec=jobs.native_spec()
    cp=(ROOT/spec['models']['H0']['source']['path']).parent/'checkpoint.pt'
    files=[ROOT/'scripts/c24.py',ROOT/'scripts/c24.sh',KIT/'RUN.md',KIT/'protocol.json',cp]
    files.extend(sorted((ROOT/'src/jungle_nnue').rglob('*.py')))
    files.extend(sorted((ROOT/'engine/native').glob('*.cpp')))
    return dict(spec=spec,protocol=PROTOCOL,code={str(p.relative_to(ROOT)):sha(p) for p in files},
                cpus=jobs.cores(),platform=platform.platform(),runtime=sys.version)


def run(mode):
    require(OUT.name=='20261220-v1' and OUT.parent.name=='rl-c24' and jobs.OUT==OUT and data.OUT==OUT,'isolation')
    identity=binding()
    manifest=OUT/'manifest.json'
    if not manifest.exists():
        require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'tree must be clean')
        write(manifest,dict(binding=identity,revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                            diff=[],started=ctl.START,run='C24-'+OUT.name))
    require(read(manifest)['binding']==identity,'resume mismatch')
    for name in ('history.gz','history.json'):
        if not (OUT/name).exists():
            write(OUT/name,(OLD/name).read_bytes())
        require(sha(OUT/name)==sha(OLD/name),'prior table')
    for name in ('RUN.md','protocol.json','deferred.md'):
        write(OUT/name,(KIT/name).read_bytes())
    ctl.tick('验证 H0、Misty、断点续训和原生部署',stage='S0')
    pre=OUT/'preflight.json'
    if not pre.exists():
        write(pre,preflight())
    ctl.tick('对 C23 全部开局与轨迹排重',pre,stage='S1')
    history=old_keys()
    q=OUT/'queues.gz'
    if not q.exists():
        pool=data.queues(CFG['seed_base'],[('main',2,512),('standard',3,64),('external',4,64),
                                           ('dev',1,384),('train',0,4096)],history)
        pool['queues']['pilot']=[]
        write(q,jobs.compress(pool))
    book=jobs.get(q)['queues']
    frozen=dict(profile=CFG['profile'],protocol=CFG,training=dict(device=read(pre)['device'],
        optimizer=read(pre)['adam'],fp32=1e-5,native=1e-12),manifest=sha(manifest),preflight=sha(pre),
        book=sha(q),history=sha(OUT/'history.json'),prior=sha(OUT/'prior.json'))
    fp=OUT/'freeze.json'
    if not fp.exists():
        write(fp,frozen)
        fp.chmod(0o444)
    require(frozen==read(fp) and ctl.s['freeze_sha256'] in (None,sha(fp)),'lock')
    ctl.tick('生成全新 H0 自对弈',fp,stage='S2',profile='C24-L',freeze_sha256=sha(fp),
             targets=dict(train=1024,dev=128,exports=6,games=14720))
    workers=jobs.Workers(identity['spec'])
    try:
        lock=data.collect(workers,book,frozen,history)
    finally:
        workers.close()
    del history
    ctl.tick('六个末点训练、导出和一致性核验',OUT/'indices.json',stage='S3')
    from ..c23.fit import train
    spec=train(frozen,lock,groups=[('R3','R2','R1')])
    require(len(spec['models'])==7,'models')
    ctl.tick('开始独立换色赛',OUT/'models.json',stage='S4')
    match.run(book,spec,sha(fp))
    ctl.tick('独立复算与打包',stage='S5',pending_job=None)
    from .review import deliver
    deliver(book)
