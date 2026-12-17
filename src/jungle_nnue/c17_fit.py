"""C17 fixed-final matched CPU training. No calibration or held-out selection."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from . import playground_simd as assets
from .c11_prepare import RelationNetwork, record, tensors, weight_hash
from .c16_policy import onehot
from .c12_session import Session
from .c15_collect import ROOT, checked, reference, sources
from .c17_short_train import ARMS, immutable, matched_plan, BASE as COVER
from .c3_training import losses, verified_export
from .engine.native_accumulator import column_mask
from .engine.native_terra import export_model, NativeEvaluator
from .engine.profiles import HASH, digest
from .engine.rules import Position
from .pikafish_transfer.relation_inference import RelationCPU
from .restart_matches import _write

CONFIG = ROOT/'configs/experiments/rl-c17/short-train.json'
CFG = assets.read(CONFIG)
BASE = COVER.parent/'fit-v1'
BUDGET = CFG['prospective_budget']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_inputs():
    c = CFG
    for key in ('checkpoint','start_model','teacher_manifest','teacher_training_rows'):
        checked(c[key])
    receipt = assets.read(checked(c['coverage_receipt']))
    for ref in receipt['evidence']:
        checked(ref)
    roots = assets.read(COVER/'roots.json')
    plan = assets.read(checked(c['sampler']))
    batches = plan['batches']
    teacher = {r['id']:r for r in assets.read(checked(c['teacher_rows']))}
    pools = {a:assets.read(checked(c['arms'][a]['ref'])) for a in ARMS}
    require(matched_plan(pools, roots, [b['anchor_ids'] for b in batches],
                         [b['teacher_control_ids'] for b in batches], c['seed'])==plan, 'root ordering')
    hold = assets.read(checked(c['heldout_unprotected']['ref']))
    original = assets.read(checked(c['heldout']['ref']))
    require(len(hold)==127 and {r['root'] for r in hold} ==
            {r['root'] for r in original} - set(c['heldout_unprotected']['excluded_roots']), 'holdout ids')
    require(not ({r['source_family'] for r in roots if r['split']=='fit'} &
                 {r['source_family'] for r in roots if r['split']=='heldout'}), 'family leakage')
    x = [[i for b in batches for i in b[field]] for field in ('anchor_ids','teacher_control_ids')]
    samples = {a:[record(pool[j],pool[j]['target']) for b in batches for j in b['pool_indices']]
               for a,pool in pools.items()}
    samples['teacher-control'] = [teacher[i] for i in x[1]]
    return samples, [teacher[i] for i in x[0]], hold


def start():
    model = RelationNetwork(CFG['spec'], seed=CFG['seed'])
    model.load_state_dict(torch.load(checked(CFG['checkpoint']), map_location='cpu', weights_only=True)['model'])
    require(weight_hash(model)==CFG['start_weights_sha256'], 'M1 initial weights')
    args = dict(CFG['optimizer'])
    require(args.pop('name')=='Adam', 'optimizer')
    torch.manual_seed(CFG['seed'])
    return model, torch.optim.Adam(model.parameters(), lr=args.pop('learning_rate'), **args)


def update(model, opt, data, anchors, step):
    def ce(batch, size):
        inputs, targets, _ = batch
        sl = slice(step*size,(step+1)*size)
        return losses(model(*(v[sl] for v in inputs)), targets[sl])[0]
    opt.zero_grad(set_to_none=True)
    loss = CFG['loss']['new_or_control_mass']*ce(data,16) + CFG['loss']['teacher_anchor_mass']*ce(anchors,4)
    require(torch.isfinite(loss).item(), 'nonfinite loss')
    loss.backward()
    require(all(torch.isfinite(v.grad).all().item() for v in model.parameters()
                if v.grad is not None), 'nonfinite gradient')
    opt.step()
    require(all(torch.isfinite(v).all().item() for v in model.parameters()), 'nonfinite parameters')
    return loss.item()


def save(path, key, model, opt, trace):
    tmp = path.with_suffix('.part')
    torch.save(dict(key=key, weights=weight_hash(model), model=model.state_dict(),
                    optimizer=opt.state_dict(), rng=torch.random.get_rng_state(), loss=trace),tmp)
    os.replace(tmp,path)


def restore(path, key, model, opt):
    if not path.exists():
        return []
    state = torch.load(path, map_location='cpu', weights_only=True)
    require(state['key']==key and len(state['loss'])<=CFG['steps'], 'checkpoint identity')
    model.load_state_dict(state['model'])
    require(weight_hash(model)==state['weights'], 'checkpoint weights')
    opt.load_state_dict(state['optimizer'])
    torch.random.set_rng_state(state['rng'])
    return state['loss']


def diagnostics(portable, hold):
    pred = np.array([portable.predict(record(r,r['target'])) for r in hold])
    target = np.array([r['target'] for r in hold])
    require(np.isfinite(pred).all() and np.allclose(pred.sum(axis=1),1), 'invalid prediction')
    outcomes = np.asarray([[onehot(x) for x in r['outcomes']] for r in hold])
    require(outcomes.shape==(len(hold),4,3) and np.array_equal(outcomes.mean(1),target),'holdout targets')
    return dict(n=len(hold), brier=float(np.square(pred[:,None,:]-outcomes).sum(axis=2).mean()),
                mean_target_brier=float(np.square(pred-target).sum(axis=1).mean()),
                ce=float(-(target*np.log(np.maximum(pred,1e-15))).sum(axis=1).mean()),
                probabilities=pred.tolist())


def export(folder, name, key, model, data, samples, hold, trace, library):
    path = folder/'portable.json'
    provenance = dict(weights_sha256=weight_hash(model), start=CFG['start_weights_sha256'],
                      seed=CFG['seed'], step=len(trace), arm=name, binding=key)
    fp32 = verified_export(path,model,provenance,data[0],samples[:32])
    ref = reference(path)
    artifact = export_model(path,folder/'native',ref['sha256'])
    native = NativeEvaluator(artifact,checked(library),ref['sha256'],reference(artifact)['sha256'])
    try:
        portable = RelationCPU(assets.read(path))
        metrics = diagnostics(portable,hold)
        pred = [native.probabilities(Position.from_dict(r['state'])) for r in hold]
        error = float(np.abs(np.asarray(pred)-metrics['probabilities']).max())
        require(error<1e-12 and fp32<1e-5, 'export mismatch')
        unsafe = [j for j,v in enumerate(column_mask(native)) if not v]
    finally:
        native.close()
    return dict(source=ref,artifact=reference(artifact),unsafe=unsafe,provenance=provenance,
                fp32=fp32,native_error=error,metrics=metrics,loss=trace)


def fit(lease, folder, library, smoke=False):
    samples, anchor_rows, hold = load_inputs()
    anchors = tensors(anchor_rows,CFG['spec'])
    output = {}
    for name, rows in samples.items():
        if lease.pulse(stage='fit',arm=name,step=0):
            return
        dest = folder/name
        dest.mkdir(exist_ok=True)
        key = digest([lease.identity,name])
        data = tensors(rows,CFG['spec'])
        model,opt = start()
        checkpoint = dest/'checkpoint.pt'
        trace = restore(checkpoint,key,model,opt)
        for i in range(len(trace),2 if smoke else CFG['steps']):
            trace.append(update(model,opt,data,anchors,i))
            if (i+1)%4==0 or lease.stop.exists() or smoke:
                save(checkpoint,key,model,opt,trace)
                if lease.pulse(stage='fit',arm=name,step=i+1):
                    return
                if smoke and i==0:
                    expected = update(model,opt,data,anchors,1)
                    expected_weights = weight_hash(model)
                    model,opt = start()
                    trace = restore(checkpoint,key,model,opt)
        if smoke:
            require(trace[-1]==expected and weight_hash(model)==expected_weights, 'resume mismatch')
        last = dest/'result.json'
        if last.exists():
            item = assets.read(last)
            require(item['provenance']['binding']==key and item['loss']==trace and
                    item['provenance']['weights_sha256']==weight_hash(model), 'export binding')
            checked(item['source'])
            checked(item['artifact'])
        else:
            item = export(dest,name,key,model,data,rows,hold,trace,library)
            immutable(last,item)
        output[name] = item
        print(name,len(trace),item['metrics']['brier'],item['native_error'],flush=True)
    immutable(folder/'models.json',output)
    immutable(folder/'baseline.json',diagnostics(RelationCPU(assets.read(checked(CFG['start_model']))),hold))
    lease.pulse(stage='exported')


def run(folder, smoke):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(smoke or not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty tree')
    lib = assets.frozen_binding(ROOT,HASH,'M1')['library']
    proto = dict(config=reference(CONFIG),sources=sources(),torch=str(torch.__version__),
                 python=sys.version,library=lib,smoke=smoke,
                 revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    with Session(folder,digest(proto),BUDGET['training_activity_seconds']) as lease:
        immutable(folder/'protocol.json',proto)
        fit(lease,folder,lib,smoke)


if __name__=='__main__':
    if sys.argv[1:] == ['smoke']:
        with tempfile.TemporaryDirectory(dir=COVER.parent) as tmp:
            run(Path(tmp),True)
    elif sys.argv[1:] == ['run']:
        run(BASE,False)
    else:
        raise SystemExit('smoke | run')
