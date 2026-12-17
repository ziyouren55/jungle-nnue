"""Frozen NN probability diagnostics; temperature/bias never alter network weights."""
import json,math
from pathlib import Path
import numpy as np
from . import playground_simd as assets
from .c15_collect import ROOT,checked,reference
from .c16_policy import onehot
from .engine.rules import Position
from .engine.context import observation
from .engine.profiles import HASH
from .restart_matches import _write
CONFIG=ROOT/'configs/experiments/rl-c17/calibration.json'
def calibrated(p,temperature,bias,floor):
    logits=np.log(np.maximum(p,floor))/temperature;logits[:,2]+=bias;logits-=logits.max(1,keepdims=True);q=np.exp(logits);return q/q.sum(1,keepdims=True)
def metrics(p,labels,floor,bins):
    y=np.asarray(labels);target=y.mean(1);brier=np.square(y-p[:,None,:]).sum(2).mean();ce=-(target*np.log(np.maximum(p,floor))).sum(1).mean();details=[];ece=[]
    for k in range(3):
        error=0.;rows=[]
        for b in range(bins):
            mask=(p[:,k]>=b/bins)&((p[:,k]<(b+1)/bins) if b<bins-1 else (p[:,k]<=1))
            if mask.any():
                predicted=float(p[mask,k].mean());observed=float(target[mask,k].mean());n=int(mask.sum());error+=n/len(p)*abs(predicted-observed);rows.append(dict(bin=b,roots=n,predicted=predicted,observed=observed))
        ece.append(error);details.append(rows)
    return dict(roots=len(p),brier=float(brier),cross_entropy=float(ce),mean_predicted=p.mean(0).tolist(),mean_observed=target.mean(0).tolist(),class_ece=ece,reliability=details)
def fit(p,labels,cfg):
    target=np.asarray(labels).mean(1);candidates=[]
    for t in cfg['temperatures']:
        for b in cfg['draw_biases']:
            q=calibrated(p,t,b,cfg['probability_floor']);loss=float(-(target*np.log(np.maximum(q,cfg['probability_floor']))).sum(1).mean());candidates.append((loss,abs(math.log(t))+abs(b),t,b))
    _,_,t,b=min(candidates);return dict(temperature=t,draw_bias=b)
def score_dataset(predictions,labels,families,cfg,holdout):
    train=np.asarray([not holdout(f) for f in families]);test=~train
    if not train.any() or not test.any():raise ValueError('family calibration split empty')
    result={}
    for name,p in predictions.items():
        params=fit(p[train],np.asarray(labels)[train,:4],cfg);q=calibrated(p,params['temperature'],params['draw_bias'],cfg['probability_floor'])
        raw=metrics(p[test],np.asarray(labels)[test,4:],cfg['probability_floor'],cfg['bins']);adjusted=metrics(q[test],np.asarray(labels)[test,4:],cfg['probability_floor'],cfg['bins'])
        deltas=np.square(np.asarray(labels)[test,4:]-q[test,None,:]).sum(2).mean(1)-np.square(np.asarray(labels)[test,4:]-p[test,None,:]).sum(2).mean(1)
        groups={f:float(deltas[np.asarray(families)[test]==f].mean()) for f in sorted(set(np.asarray(families)[test]))};values=np.asarray(list(groups.values()));rng=np.random.default_rng(cfg['bootstrap_seed']);idx=rng.integers(0,len(values),(20000,len(values)))
        result[name]=dict(fit_roots=int(train.sum()),heldout_roots=int(test.sum()),parameters=params,raw=raw,calibrated=adjusted,calibrated_minus_raw=float(values.mean()),ci95=np.quantile(values[idx].mean(1),[.025,.975]).tolist())
    return result
def predict(roots,models):
    predictions={};errors={}
    for name,model in models.items():
        source=model['source'];artifact=model['artifact'];portable=assets.portable_model(str(ROOT),source['path'],source['sha256']);protocol=assets.frozen_binding(ROOT,HASH,'M1');ev=assets.evaluator(ROOT,dict(protocol,models={name:model}),name)
        try:
            values=[];error=0.
            for root in roots:
                pos=Position.from_dict(root['position']);p=np.asarray(portable.predict(observation(pos)));native=np.asarray(ev.probabilities(pos));error=max(error,float(np.abs(p-native).max()));values.append(p)
            if error>1e-11:raise ValueError('calibration native/portable model differs')
            predictions[name]=np.asarray(values);errors[name]=error
        finally:ev.close()
    return predictions,errors
def main():
    cfg=assets.read(CONFIG);out=ROOT/cfg['output'];out.mkdir(parents=True,exist_ok=False);source=ROOT/cfg['source'];receipt=assets.read(ROOT/cfg['receipt'])
    for r in receipt['evidence']:checked(r)
    proto=assets.read(source/'protocol.json');roots=assets.read(source/'roots.json');summary=assets.read(source/'summary.json');labels=[[onehot(y).tolist() for y in m['outcomes']] for m in summary['root_metrics']]
    predictions,errors=predict(roots,proto['binding']['models']);families=[r['family'] for r in roots];results=score_dataset(predictions,labels,families,cfg,lambda f:f%2==1)
    _write(out/'predictions.json',dict(predictions={n:p.tolist() for n,p in predictions.items()},labels=labels,families=families,roots=[r['state_sha256'] for r in roots]))
    _write(out/'summary.json',dict(record_date=cfg['record_date'],kind='reused_C16_development_calibration',source=reference(Path(__file__)),config=reference(CONFIG),results=results,native_reference_errors=errors,fit_rule='even opening families, repetitions 0..3',validation_rule='odd opening families, repetitions 4..7',network_weights_updated=False,evidence=[reference(source/'protocol.json'),reference(source/'roots.json'),reference(source/'summary.json'),reference(out/'predictions.json')]))
    print(json.dumps(results,ensure_ascii=False))
if __name__=='__main__':main()
