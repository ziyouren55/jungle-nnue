"""C16 controlled joint policy and held-out categorical target diagnostics."""
from collections import defaultdict
import math
import numpy as np
from .engine.exploration import near_move
from .engine.game import Game,position_hash
from .engine.profiles import digest
from .engine.verification import replay

POLICY='c14-near-both-3072-first24-v1'
def select(position,result,case,offset,probe,config):
    if (config['active_halfmoves'],config['probability'],config['gap'],config['probe_nodes'])!=(24,.25,.05,8192):raise ValueError('controlled policy differs from frozen near rule')
    class IncompleteProbe(Exception):pass
    saved=[]
    def guarded(child,limits,index):
        d=probe(child,limits,index);saved.append(d)
        if d['result']['completed_depth']==0:raise IncompleteProbe
        return d
    try:return near_move(position,result,config['seed'],case,offset,guarded)
    except IncompleteProbe:
        alt=next(it['move'] for it in reversed(result['iterations'][:-1]) if it['move']!=result['move'])
        return result['move'],dict(alt=alt,probes=saved,probability=0.,take=False,rejected='zero_complete_probe')

def prefix(log,turns,anchor,opening_plies=16):
    offset=next((i+opening_plies for i,t in enumerate(turns) if t['actor']=='M1'),None)
    if offset is None:raise ValueError('no M1 root')
    partial=dict(log,moves=log['moves'][:offset],final=anchor['position'],result=None)
    game=Game.replay(partial);states=replay(partial)
    if game.position.to_dict()!=anchor['position'] or position_hash(game.position)!=anchor['state_sha256'] or states[-1]!=anchor['position']:raise ValueError('complete root/prefix mismatch')
    return partial,offset

def onehot(outcome):
    if outcome not in (-1,0,1):raise ValueError('invalid MC outcome')
    return np.asarray([outcome==1,outcome==-1,outcome==0],dtype=float)
def target_metrics(outcomes,baseline,fit):
    if len(outcomes)!=2*fit or fit<2:raise ValueError('two disjoint replicate blocks required')
    labels=np.asarray([onehot(x) for x in outcomes]);a,b=labels[:fit],labels[fit:];soft=a.mean(0);heldout=b.mean(0);all_mean=labels.mean(0)
    brier=lambda q:float(np.square(b-q).sum(1).mean())
    entropy=-sum(float(x)*math.log2(float(x)) for x in all_mean if x)
    return dict(fit_mean=soft.tolist(),heldout_mean=heldout.tolist(),all_mean=all_mean.tolist(),soft_brier=brier(soft),single_brier=brier(a[0]),deterministic_brier=brier(onehot(baseline)),half_total_variation=float(np.abs(soft-heldout).sum()/2),entropy_bits=entropy,distinct_outcomes=len(set(outcomes)),unanimous=len(set(outcomes))==1)

def summarize(rows,roots,config):
    groups=defaultdict(list)
    for r in rows:groups[r['root']].append(r)
    if set(groups)!=set(range(len(roots))) or len(roots)!=config['roots']:raise ValueError('root coverage')
    metrics=[]
    for i,root in enumerate(roots):
        g=sorted(groups[i],key=lambda r:r['replicate'])
        if [r['replicate'] for r in g]!=list(range(config['replicates'])):raise ValueError('replicate schedule')
        m=target_metrics([r['outcome'] for r in g],root['baseline_outcome'],config['fit_replicates'])
        m.update(root=i,family=root['family'],producer_side=root['producer_side'],state_sha256=root['state_sha256'],outcomes=[r['outcome'] for r in g],distinct_trajectories=len({r['trajectory'] for r in g}),baseline_trajectory_repeats=sum(r['trajectory']==root['baseline_trajectory'] for r in g),protected_overlap=any(r['protected_overlap'] for r in g),interventions=sum(r['interventions'] for r in g),eligible_for_training=False)
        metrics.append(m)
    families=defaultdict(list)
    for m in metrics:families[m['family']].append(m)
    if any(len(g)!=config.get('roots_per_family',2) or {r['producer_side'] for r in g}!={-1,1} for g in families.values()):raise ValueError('opening family/color coverage')
    delta=np.asarray([np.mean([m['soft_brier']-m['single_brier'] for m in g]) for _,g in sorted(families.items())]);rng=np.random.default_rng(config['bootstrap_seed']);idx=rng.integers(0,len(delta),(20000,len(delta)))
    total=sum(r['main_nodes']+r['probe_nodes'] for r in rows);wdl=[sum(r['outcome']==v for r in rows) for v in (1,0,-1)]
    result=dict(roots=len(roots),opening_families=len(families),new_rollouts=len(rows),reused_deterministic_rollouts=len(roots),wdl=wdl,score=(wdl[0]+wdl[1]/2)/len(rows),mean_soft_brier=float(np.mean([m['soft_brier'] for m in metrics])),mean_single_brier=float(np.mean([m['single_brier'] for m in metrics])),mean_deterministic_brier=float(np.mean([m['deterministic_brier'] for m in metrics])),soft_minus_single=float(delta.mean()),soft_minus_single_ci95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),mean_half_total_variation=float(np.mean([m['half_total_variation'] for m in metrics])),unanimous_roots=sum(m['unanimous'] for m in metrics),roots_with_multiple_trajectories=sum(m['distinct_trajectories']>1 for m in metrics),protected_overlap_roots=sum(m['protected_overlap'] for m in metrics),interventions=sum(r['interventions'] for r in rows),probe_calls=sum(r['probe_calls'] for r in rows),main_nodes=sum(r['main_nodes'] for r in rows),probe_nodes=sum(r['probe_nodes'] for r in rows),probe_node_fraction=sum(r['probe_nodes'] for r in rows)/total if total else 0,main_decisions=sum(r['decisions'] for r in rows),root_metrics=metrics,training=False,external_matches=False)
    return result
