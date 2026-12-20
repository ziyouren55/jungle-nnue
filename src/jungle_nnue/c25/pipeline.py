"""Matched fresh-experience comparison starting at frozen C24 parents."""
import subprocess
import zipfile
from ..c23 import control as ctl,jobs,data
from ..c23.control import ROOT,KIT,CFG,OUT,read,write,require,sha
from ..c24.pipeline import binding,preflight,old_keys,OLD
from ..c24 import match
from .collect import collect

PREV=ROOT/'artifacts/runs/rl-c24/20261220-v1'
ARCHIVE=PREV/'C24-review-compact-20261220.zip'


def parents():
    import json
    require(sha(ARCHIVE)==CFG['c24_sha'],'C24 archive')
    refs={}
    with zipfile.ZipFile(ARCHIVE) as z:
        models=json.loads(z.read('models.json'))
        checkpoints=json.loads(z.read('checkpoints.json'))
        for seed,name in CFG['parents'].items():
            for arm,prior in [('G1',name),('Mix',name.replace('R2','R3'))]:
                ref=models['models'][prior]
                result=json.loads(z.read(f'fit/{prior}/result.json'))
                folder=PREV/'fit'/prior
                require(result['ref']==ref and result==read(folder/'result.json') and
                        all(sha(ROOT/v['path'])==v['sha256'] for v in ref.values()),'previous export')
                require(sha(folder/'step-1024.pt')==checkpoints[prior][-1],'parent checkpoint')
                refs[arm+'-'+seed]=ref
    return refs


def restore_parent(base,seed):
    import torch
    from ..value_training import weight_hash
    folder=PREV/'fit'/CFG['parents'][str(seed)]
    meta=read(folder/'result.json')
    x=torch.load(folder/'step-1024.pt',map_location='cpu',weights_only=True)
    base.load_state_dict(x['model'])
    require(x['step']==1024 and x['key']==meta['key'] and weight_hash(base)==meta['weights'],'parent')


def run(mode):
    require(OUT.name=='20261221-v1' and OUT.parent.name=='rl-c25' and jobs.OUT==OUT and data.OUT==OUT,'isolation')
    identity=binding()
    refs=parents()
    identity['references']=refs
    for f in ('scripts/c25.sh','scripts/c25.py'):
        identity['code'][f]=sha(ROOT/f)
    manifest=OUT/'manifest.json'
    if not manifest.exists():
        require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'tree must be clean')
        write(manifest,dict(binding=identity,revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                            diff=[],started=ctl.START,run='C25-'+OUT.name))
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
    ctl.tick('对 C23、C24 全部开局与轨迹排重',pre,stage='S1')
    history=old_keys()
    history.update(old_keys(ARCHIVE,'prior24',('collection','main','standard','external')))
    q=OUT/'queues.gz'
    if not q.exists():
        pool=data.queues(CFG['seed_base'],[('main',2,256),('standard',3,64),('external',4,64),
                                           ('dev',1,384),('train',0,4096)],history)
        pool['queues']['pilot']=[]
        write(q,jobs.compress(pool))
    book=jobs.get(q)['queues']
    frozen=dict(profile=CFG['profile'],protocol=CFG,training=dict(device=read(pre)['device'],
        optimizer=read(pre)['adam'],fp32=1e-5,native=1e-12),manifest=sha(manifest),preflight=sha(pre),
        book=sha(q),history=sha(OUT/'history.json'),prior=sha(OUT/'prior.json'),prior24=sha(OUT/'prior24.json'))
    fp=OUT/'freeze.json'
    if not fp.exists():
        write(fp,frozen)
        fp.chmod(0o444)
    require(frozen==read(fp) and ctl.s['freeze_sha256'] in (None,sha(fp)),'lock')
    ctl.tick('配对采集 H0 与 G1 新经验',fp,stage='S2',profile='C25-L',freeze_sha256=sha(fp),
             targets=dict(train=1024,dev=128,exports=4,games=8832))
    spec=jobs.native_spec()
    spec['models'].update(refs)
    workers=jobs.Workers(spec)
    try:
        lock=collect(workers,book,frozen,history)
    finally:
        workers.close()
    del history
    ctl.tick('四个末点训练、导出和一致性核验',OUT/'indices.json',stage='S3')
    from ..c23.fit import train
    spec=train(frozen,lock,groups=[('A','C')],parent=restore_parent,
               indexer=lambda arm,seed:'all' if arm=='C' else f'self-{seed}')
    spec['models'].update(refs)
    write(OUT/'roster.json',spec)
    require(len(spec['models'])==9,'models')
    ctl.tick('开始独立换色赛',OUT/'models.json',stage='S4')
    match.run(book,spec,sha(fp))
    ctl.tick('独立复算与打包',stage='S5',pending_job=None)
    from .review import deliver
    deliver(book)
