"""C15 pairing, whole-family exclusions, coverage and policy-specific MC diagnostics."""
from collections import Counter,defaultdict
import hashlib
import numpy as np
from .restart_matches import _family
from .engine.game import position_hash

def family(position):
    return hashlib.sha256(_family(position).encode()).hexdigest()

def assignment(index,config):
    width=2*len(config['conditions']);k,slot=divmod(index,width)
    condition=config['conditions'][slot//2]
    return k,condition,1 if (slot+k)%2==0 else -1

def select_families(rows,config):
    width=2*len(config['conditions']);groups=defaultdict(list)
    for r in rows:groups[r['family']].append(r)
    accepted=[];excluded=[]
    for k,g in sorted(groups.items()):
        if len(g)!=width or len({(r['condition'],r['side']) for r in g})!=width:
            raise ValueError('incomplete paired family')
        (excluded if any(r['overlap'] for r in g) else accepted).append(k)
    if len(accepted)!=config['families']:raise ValueError('wrong number of eligible families')
    return accepted,excluded

def summarize(rows,config):
    accepted,excluded=select_families(rows,config);results={};groups={}
    for condition in config['conditions']:
        key=condition['id'];g=sorted((r for r in rows if r['family'] in accepted and r['condition']==key),key=lambda r:(r['family'],r['side']));groups[key]=g
        counts=Counter();seen=set();board_labels=defaultdict(set);state_labels=defaultdict(set)
        for r in g:
            counts.update(r['counts']);seen.update(r['roots'])
            for board,state in zip(r['roots'],r['state_keys'],strict=True):
                board_labels[board].add(r['outcome']);state_labels[state].add(r['outcome'])
        elapsed=sum(r['elapsed'] for r in g);n=counts['turns'];wdl=[sum(r['outcome']==v for r in g) for v in (1,0,-1)]
        results[key]=dict(budgets=condition,wdl=wdl,score=(wdl[0]+wdl[1]/2)/len(g),games=len(g),elapsed=elapsed,unique_families=len(seen),unique_per_game=len(seen)/len(g),unique_per_core_hour=3600*len(seen)/elapsed,counts=dict(counts),repeat_fraction=counts['repeat']/n,cycle4_fraction=counts['cycle4']/n,mean_depth=counts['depth']/n,high_repeat_games=sum(r['counts']['repeat']*2>=r['counts']['turns'] for r in g),board_label_conflicts=sum(len(v)>1 for v in board_labels.values()),complete_state_label_conflicts=sum(len(v)>1 for v in state_labels.values()),reasons=dict(Counter(r['reason'] for r in g)))
    rng=np.random.default_rng(config['bootstrap_seed']);indices=rng.integers(0,len(accepted),(20000,len(accepted)));comparisons={}
    pairs=[('768-768','3072-3072'),('8192-8192','3072-3072'),('768-3072','3072-3072'),('8192-3072','3072-3072'),('768-768','768-3072'),('8192-8192','8192-3072')]
    for a,b in pairs:
        x,y=groups[a],groups[b]
        if [(r['family'],r['side']) for r in x]!=[(r['family'],r['side']) for r in y]:raise ValueError('paired alignment')
        delta=np.asarray([(r['outcome']-s['outcome'])/2 for r,s in zip(x,y,strict=True)]).reshape(-1,2).mean(axis=1)
        same=lambda r,s:r['anchor'] is not None and s['anchor'] is not None and r['anchor']['state_sha256']==s['anchor']['state_sha256']
        shared=sum(same(r,s) for r,s in zip(x,y,strict=True));changed=sum(same(r,s) and r['outcome']!=s['outcome'] for r,s in zip(x,y,strict=True))
        comparisons[a+'/'+b]=dict(score_delta=float(delta.mean()),ci95=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist(),identical_first_M1_states=shared,changed_outcome_at_identical_first_M1_state=changed)
    return dict(accepted_families=accepted,excluded_families=excluded,raw_games=len(rows),valid_games=2*len(config['conditions'])*len(accepted),results=results,comparisons=comparisons)
