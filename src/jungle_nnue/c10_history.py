"""C10 original-weight replication with disjoint prospective opening cohorts."""
import os,time,subprocess,platform,traceback,shutil
from pathlib import Path
import torch
from .c3_rollouts import bound,read,write_rows,rules_families,MODEL_SPEC,evaluators
from .c3_training import read_jsonl,starting_weights
from .c5_collection import run_receipt
from .c6_evaluation import protection
from .c7_pipeline import matches,tactics
from .c8_training import record
from .data.supervision_study import committed_config
from .engine.rules import Position
from .engine.verification import replay
from .restart_matches import _binding,_family,_write,make_openings
from .pikafish_transfer.relation_model import RelationNetwork,tensors
from .value_training import weight_hash

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/experiments/rl-c10/v1.json'
CFG=read(CONFIG)
BASE=ROOT/CFG['output']
OLD=ROOT/CFG['old']
C9=ROOT/CFG['c9']
P=BASE/'protocol'
A=BASE/'history_recheck'
DATA=BASE/'data'
ROSTER={'Low-MC':'Low1729/Low-MC','Low-S':'Low1729/S-C9','W-MC':'W1729/W-MC',
        'W-S':'W1729/S-C9','R-MC':'R1729/R-MC','W-small':'W1729/W-small'}

def status(stage,**extra):
    entry=dict(stage=stage,pid=os.getpid(),time=time.time(),**extra)
    print(entry,flush=True)
    _write(BASE/'status.json',entry)

def verify():
    old=read(C9/'protocol/inputs.json')
    _binding(ROOT,old['native'])
    c6=read(_binding(ROOT,CFG['c6_config']))
    parent=read(_binding(ROOT,c6['parent']))
    torch.set_num_threads(2)
    init,h=starting_weights(ROOT,parent)
    assert h=='89265f86e857a9dc62ce141b6d5752bc45e677b0124f5a14a3f04c5cda77e47d'
    roster={'H0':old['model']}
    checks={}
    for name,folder in ROSTER.items():
        r=read(C9/'training'/folder/'result.json')
        chk=r['checkpoints'][-1]
        assert chk['path'].endswith('step-000128.pt') and r['binding']['start_weights_sha256']==h
        _binding(ROOT,chk)
        roster[name]=r['exports']['128']
        checks[name]=dict(checkpoint=chk,weights=r['weights_sha256']['128'])
    assert checks['Low-S']['weights']!=checks['W-S']['weights']
    spec={**MODEL_SPEC,'hidden':512}
    rows=[record(r,r['z']) for r in list(read_jsonl(C9/'data/W-dev.jsonl'))[:32]]
    xs=tensors(rows,spec)[0]
    portable=evaluators(ROOT,roster)[1]
    errors={}
    for name in roster:
        model=RelationNetwork(spec,seed=1729)
        model.load_state_dict(init if name=='H0' else torch.load(_binding(ROOT,checks[name]['checkpoint']),map_location='cpu',weights_only=True)['model'])
        assert weight_hash(model)==(h if name=='H0' else checks[name]['weights'])
        with torch.inference_mode():
            error=model(*xs).softmax(1)-torch.tensor([portable[name].predict(r) for r in rows])
        errors[name]=[error.abs().max().item(),(error[:,0]-error[:,1]).abs().max().item()]
        assert max(errors[name])<1e-5
    _write(A/'model_bindings.json',dict(players=roster,checkpoints=checks,h0=h,errors=errors,torch=str(torch.__version__),
         platform=platform.platform(),affinity=sorted(os.sched_getaffinity(0)),workers=CFG['workers']))
    status('tactics',errors=errors)
    guard=tactics(ROOT,A,CFG,c6,roster)
    _write(A/'guards.json',guard)
    assert guard['guards']['H0']
    return roster

def freeze(root,base,cfg):
    folder = base/'protocol'
    folder.mkdir(exist_ok=True)
    receipt = folder/'inputs.json'
    if receipt.is_file():
        saved = read(receipt)
        for ref in (*saved['opening_sets'].values(),saved['training_families'],saved['model'],saved['native']):
            _binding(root,ref)
        return saved
    c6 = read(_binding(root,cfg['c6_config']))
    parent = read(_binding(root,c6['parent']))
    c7 = read(_binding(root,cfg['c7_frozen']))
    protected, sampling = protection(root,c6,cfg['history'])
    for ref in c7['opening_sets'].values():
        for item in read(_binding(root,ref))['games']:
            protected.update(rules_families(replay(item['log'])))
    # Include already observed C7 soft-WLD continuation boards in opening exclusions.
    for item in read_jsonl(_binding(root,cfg['c7_soft_index'])):
        old = read(_binding(root,item))
        protected.update(_family(Position.from_dict(state)) for state in replay(old['log']))
    for path in sorted((OLD/'evaluation').glob('*/result.json')):
        for item in read(path)['games']:
            protected.update(rules_families(replay(read(_binding(root,item))['log'])))
    for file in (OLD/'rollouts').glob('*-index.jsonl'):
        for ref in read_jsonl(file):
            protected.update(read(_binding(root,ref))['families'])
    for path in sorted((C9/'evaluation').glob('*/result.json')):
        for item in read(path)['games']:
            protected.update(rules_families(replay(read(_binding(root,item))['log'])))
    for directory in (OLD,C9):
        for path in (directory/'protocol').glob('opening-*.json'):
            for item in read(path)['games']:
                protected.update(rules_families(replay(item['log'])))
    sampling.update(read(C9/'data/families.json'))
    _write(folder/'excluded.json',sorted(protected))
    protected.update(sampling)
    protected.update(sampling)
    opening_sets = {}
    for name,(seed,n) in cfg['openings'].items():
        settings = {'opening_seed':seed,'opening_count':n,'opening_plies':16}
        opening = make_openings(settings,protected)
        for item in opening['games']:
            protected.update(rules_families(replay(item['log'])))
        target = folder/f'opening-{name}.json'
        _write(target,opening)
        opening_sets[name] = bound(root,target)
    path = folder/'historical-training-families.json'
    _write(path,sorted(sampling))
    result = {'opening_sets':opening_sets,'training_families':bound(root,path),
              'model':c7['players']['H0'],'native':parent['native_binary'],
              'history':cfg['history'],'protected_families':len(protected),'rules':parent['rules'],
              'git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()}
    _write(receipt,result)
    return result




def downstream(frozen,report,stage):
    seen=set(read(_binding(ROOT,frozen['training_families'])))
    for r in report['games']:
        seen.update(rules_families(replay(read(_binding(ROOT,r))['log'])))
    path=BASE/'protocol'/f'protected-after-{stage}.json'
    _write(path,sorted(seen))
    return {**frozen,'training_families':bound(ROOT,path)}


def play(run,frozen,stage,players,direct,seconds):
    status(stage,players=list(players),direct=direct)
    result=matches(ROOT,BASE,CFG,run,frozen,stage,players,tuple(direct),seconds=seconds,tactical=stage not in ('probe','history'))
    if not result['passed']:raise RuntimeError((stage,result.get('status'),result.get('training_overlap_games')))
    print(stage,len(result['games']),result['wall_seconds'],flush=True)
    return result

def main():
    cfg=committed_config(ROOT,CONFIG)
    run=run_receipt(ROOT,BASE,cfg,CONFIG)
    A.mkdir(exist_ok=True)
    P.mkdir(exist_ok=True)
    shutil.copyfile(CONFIG,BASE/'config.json')
    shutil.copyfile(ROOT/'docs/experiments/rl-c10/plan.md',BASE/'plan.md')
    status('verify',deadline=run['deadline'])
    roster=verify()
    status('freeze')
    frozen=freeze(ROOT,BASE,cfg)
    probe=play(run,frozen,'probe',{k:roster[k] for k in ('H0','Low-MC')},(),600)
    frozen=downstream(frozen,probe,'probe')
    direct=[('Low-MC','H0'),('Low-MC','Low-S'),('W-MC','H0'),('W-MC','W-S'),('Low-MC','R-MC')]
    report=play(run,frozen,'history',roster,direct,8200)
    frozen=downstream(frozen,report,'history')
    for file in ('games.csv','result.json'):
        shutil.copyfile(BASE/'evaluation/history'/file,A/file)
    _write(P/'after-history.json',frozen)
    status('history_complete',games=len(report['games']))

if __name__=='__main__':
    try:main()
    except BaseException:
        status('history_error',error=traceback.format_exc())
        raise
