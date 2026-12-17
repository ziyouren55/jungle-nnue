"""C17 fresh source families and cross-stage root repetitions using frozen adapters."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp,os,sys,time,json,subprocess
from pathlib import Path
import numpy as np
from . import c15_collect as source,c16_rollouts as rolls,playground_simd as assets
from .c12_session import Session
from .c16_policy import onehot,summarize
from .c17_calibration import predict,score_dataset
from .engine.game import Game,position_hash
from .engine.rules import Position
from .engine.verification import replay
from .engine.profiles import SearchProfile,HASH,digest
from .restart_matches import _write
ROOT=source.ROOT;CONFIG=ROOT/'configs/experiments/rl-c17/coverage.json';SOURCE_CONFIG=ROOT/'configs/experiments/rl-c17/source.json'
CFG=assets.read(CONFIG);SCFG=assets.read(SOURCE_CONFIG);BASE=ROOT/CFG['output'];SRC=BASE/'source';RUN=BASE/'rollouts';BLOCKED=set()
def ref(path):return source.reference(path)
def check(item):return source.checked(item)
def bind():
    b=source.binding();b.update(schema='jungle-c17-coverage-binding-v1',config=ref(CONFIG),source_config=ref(SOURCE_CONFIG));return b
def configure_source(proto=None):
    source.CFG=SCFG;source.CONFIG=SOURCE_CONFIG;source.BASE=SRC;source.WIDTH=2;source.PROTO=proto;source.BLOCKED=BLOCKED
def configure_rollouts(proto,roots):
    rolls.CFG=CFG;rolls.CONFIG=CONFIG;rolls.BASE=RUN;rolls.PROTO=proto;rolls.ROOTS=roots;rolls.BLOCKED=BLOCKED;rolls.PROFILE=SearchProfile('collect',HASH,nodes=CFG['nodes'])
def stop_link(folder):
    folder.mkdir(parents=True,exist_ok=True);p=folder/'STOP'
    if p.is_symlink():
        if os.readlink(p)!='../STOP':raise ValueError('stage stop link changed')
    elif p.exists():raise ValueError('unexpected stage stop file')
    else:p.symlink_to('../STOP')
def history_file(item):
    file=check(item);packet=assets.read(file);d=packet['data']
    if digest(d)!=packet['sha256'] or not d.get('complete',True):raise ValueError('historical trajectory checksum')
    return [source.family(Position.from_dict(s)) for s in replay(d['log'])[9:]]
def init_lane(queue):os.sched_setaffinity(0,{queue.get()})
def prepare_history(lease,b):
    path=BASE/'source-protocol.json'
    if path.exists():
        p=assets.read(path)
        if p['binding']!=b:raise ValueError('source binding changed')
        for r in [p['book'],p['blocked'],p['future_eval'],*p['history_inputs']]:check(r)
        return p
    old=assets.read(ROOT/'artifacts/runs/rl-c15/collect-v1/protocol.json');items=[];inputs=[]
    global BLOCKED
    BLOCKED=set(assets.read(check(old['blocked'])));inputs.append(old['blocked'])
    for folder,receipt in [('artifacts/runs/rl-c15/collect-v1','docs/experiments/rl-c15/summary.json'),('artifacts/runs/rl-c16/continuations-v1','docs/experiments/rl-c16/summary.json')]:
        info=assets.read(ROOT/receipt)
        for r in info['evidence']:check(r);inputs.append(r)
        entries=assets.read(ROOT/folder/'records.json');prefix='game-' if 'c15' in folder else 'case-';items.extend(r for r in entries if Path(r['path']).name.startswith(prefix))
    ctx=mp.get_context('fork');queue=ctx.Queue()
    for core in CFG['cores']:queue.put(core)
    with ProcessPoolExecutor(len(CFG['cores']),mp_context=ctx,initializer=init_lane,initargs=(queue,)) as pool:
        for i,keys in enumerate(pool.map(history_file,items,chunksize=1)):
            BLOCKED.update(keys)
            if lease.pulse(stage='history',done=i+1,total=len(items)):return None
    inputs.extend(items);configure_source()
    reserve=source.openings(SCFG['holdout_seed'],SCFG['holdout_families'],BLOCKED,lease,'future_eval_reserve')
    if reserve is None:return None
    old_eval=assets.read(check(old['holdout']));future=dict(games=old_eval['games']+reserve['games'],original_count=len(old_eval['games']),reserve_count=len(reserve['games']));_write(BASE/'future-eval.json',future);inputs.append(old['holdout'])
    BLOCKED.update(source.family(Position.from_dict(s)) for g in reserve['games'] for s in replay(g['log'])[9:])
    book=source.openings(SCFG['seed'],SCFG['families']+SCFG['reserve'],BLOCKED,lease,'source_openings')
    if book is None:return None
    _write(BASE/'blocked.json',sorted(BLOCKED));_write(BASE/'openings.json',book)
    p=dict(schema='jungle-c17-source-protocol-v1',binding=b,book=ref(BASE/'openings.json'),blocked=ref(BASE/'blocked.json'),future_eval=ref(BASE/'future-eval.json'),history_inputs=inputs);_write(path,p);return p
def candidates(data):
    states=replay(data['log']);seen=set();slots=[]
    for i,state in enumerate(states[16:-1],16):
        if state['side']!=data['producer_side']:continue
        p=Position.from_dict(state);family=source.family(p)
        if family in seen:continue
        seen.add(family);slots.append(dict(offset=i,position=state,state_sha256=position_hash(p),board_family=family))
    return slots
def annotate_source(data):
    return dict(data,unique_M1_root_supply=len(candidates(data)))
def select_slots(slots,seen,count):
    usable=[r for r in slots if r['board_family'] not in seen]
    if len(usable)<count:return None
    indexes=[j*(len(usable)-1)//(count-1) for j in range(count)]
    return [dict(usable[i],relative_slot=j,relative_slots=count) for j,i in enumerate(indexes)]
def population(last,proto):
    configure_source(proto);seen=set();roots=[];keep=[];excluded=[]
    for k in range(last):
        packets=[source.load_record(2*k+s) for s in (0,1)];data=[p['data'] for p in packets]
        if any(d['overlap'] or d.get('unique_M1_root_supply',0)<CFG['roots_per_game'] for d in data):excluded.append(k);continue
        temporary=set(seen);selected=[]
        for d,p in zip(data,packets):
            slots=select_slots(candidates(d),temporary,CFG['roots_per_game'])
            if slots is None:break
            for slot in slots:
                off=slot['offset'];state=slot['position'];h=dict(d['log'],moves=d['log']['moves'][:off],final=state,result=None);g=Game.replay(h)
                if g.position.to_dict()!=state or position_hash(g.position)!=slot['state_sha256']:raise ValueError('source prefix differs')
                selected.append(dict(slot,source_family=k,producer_side=d['producer_side'],history=h,source_game=ref(source.game_path(d['id'])),baseline_outcome=d['log']['result']['winner']*d['producer_side'],baseline_trajectory=digest([m['move'] for m in d['log']['moves'][off:]]),eligible_for_training=False));temporary.add(slot['board_family'])
        if len(selected)!=CFG['roots_per_family']:excluded.append(k);continue
        rank=len(keep);keep.append(k);seen=temporary
        for r in selected:r.update(id=len(roots),family=rank,split='heldout' if rank%4==3 else 'fit');roots.append(r)
        if len(keep)==SCFG['families']:break
    return roots,keep,excluded
def run_sources(lease,proto):
    configure_source(proto);stop_link(SRC);BLOCKED.clear();BLOCKED.update(assets.read(check(proto['blocked'])));source.BLOCKED=BLOCKED
    ctx=mp.get_context('fork');queue=ctx.Queue()
    for core in CFG['cores']:queue.put(core)
    last=SCFG['families'];first=0
    with ProcessPoolExecutor(len(CFG['cores']),mp_context=ctx,initializer=source.initialize,initargs=(queue,proto)) as pool:
        try:
            while True:
                if last>SCFG['families']+SCFG['reserve']:raise ValueError('source reserve exhausted')
                pending={pool.submit(source.play_task,(i,lease.attempt),annotate_source) for i in source.missing(first,last)}
                while pending:
                    done,pending=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                    for f in done:
                        index=f.result()
                        if index is not None:print('c17 source',index,flush=True)
                    if lease.pulse(stage='sources',done=len(list(SRC.glob('game-*.json'))),total=2*last):return None
                roots,keep,excluded=population(last,proto)
                if len(keep)==SCFG['families']:_write(BASE/'population.json',dict(accepted=keep,excluded=excluded,raw_families=last,roots=len(roots)));return roots
                first,last=last,last+SCFG['families']-len(keep)
        except BaseException:lease.stop.touch();raise
def rollout_protocol(b,roots,src_proto):
    _write(BASE/'roots.json',roots);items=[ref(BASE/'source-protocol.json'),ref(BASE/'population.json'),ref(SOURCE_CONFIG),src_proto['future_eval'],*[ref(p) for p in sorted(SRC.glob('game-*.json'))]]
    p=dict(schema='jungle-c17-rollout-protocol-v1',binding=b,roots=ref(BASE/'roots.json'),blocked=src_proto['blocked'],inputs=items,reuse='deterministic suffix labels reuse 128 source trajectories',isolation='all roots diagnostic only; prospective pools require no protected overlap');_write(RUN/'protocol.json',p);return p
def verify():
    global BLOCKED
    proto=assets.read(BASE/'source-protocol.json');configure_source(proto);BLOCKED=set(assets.read(check(proto['blocked'])));source.BLOCKED=BLOCKED
    status=assets.read(BASE/'status.json')
    if status['state']!='completed' or status['identity']!=digest(proto['binding']):raise ValueError('C17 collection incomplete')
    for n,m in proto['binding']['models'].items():source.PORTABLE[n]=assets.portable_model(str(ROOT),m['source']['path'],m['source']['sha256'])
    ctx=mp.get_context('fork');queue=ctx.Queue()
    for core in CFG['cores']:queue.put(core)
    count=len(list(SRC.glob('game-*.json')))
    with ProcessPoolExecutor(len(CFG['cores']),mp_context=ctx,initializer=init_lane,initargs=(queue,)) as pool:
        src_rows=list(pool.map(source.audit_game,range(count),chunksize=1))
    roots=assets.read(BASE/'roots.json');rproto=assets.read(RUN/'protocol.json');configure_rollouts(rproto,roots);rolls.validate(rproto)
    for n,m in proto['binding']['models'].items():rolls.PORTABLE[n]=source.PORTABLE[n]
    queue=ctx.Queue()
    for core in CFG['cores']:queue.put(core)
    with ProcessPoolExecutor(len(CFG['cores']),mp_context=ctx,initializer=init_lane,initargs=(queue,)) as pool:
        rows=[]
        for row in pool.map(rolls.audit_case,range(CFG['roots']*CFG['replicates']),chunksize=1):rows.append(row);print('c17 audited',row['id'],flush=True)
    result=summarize(rows,roots,CFG);result.update(schema='jungle-c17-coverage-summary-v1',run=digest(rproto),record_date=CFG['record_date'],activity_seconds=status['used'],source_raw_games=count,source_valid_games=128,zero_probes=sum(r['zero_probes'] for r in rows),eligible_decisions=sum(r['eligible'] for r in rows))
    stage={}
    for j in range(CFG['roots_per_game']):
        selected=[m for m in result['root_metrics'] if roots[m['root']]['relative_slot']==j];stage[str(j)]=dict(roots=len(selected),mean_ply=float(np.mean([roots[m['root']]['position']['ply'] for m in selected])),soft_brier=float(np.mean([m['soft_brier'] for m in selected])),single_brier=float(np.mean([m['single_brier'] for m in selected])),unanimous=sum(m['unanimous'] for m in selected))
    result['stage_metrics']=stage
    dest=RUN/'summary.json'
    if dest.exists() and assets.read(dest)!=result:raise ValueError('coverage aggregation changed')
    if not dest.exists():_write(dest,result)
    index=[ref(p) for p in sorted(SRC.glob('game-*.json'))]+[ref(p) for p in sorted(SRC.glob('audit-*.json'))]+[ref(rolls.case_path(i)) for i in range(len(rows))]+[ref(RUN/f'audit-{i:04}.json') for i in range(len(rows))];_write(BASE/'records.json',index)
    params=assets.read(ROOT/'configs/experiments/rl-c17/calibration.json');predictions,errors=predict(roots,proto['binding']['models']);labels=[[onehot(y).tolist() for y in m['outcomes']] for m in result['root_metrics']];cal=score_dataset(predictions,labels,[r['family'] for r in roots],params,lambda f:f%4==3);_write(BASE/'expanded-calibration.json',dict(results=cal,native_reference_errors=errors,network_weights_updated=False))
    pools={a:[] for a in ('deterministic-hard','controlled-hard','controlled-soft4')};heldout=[]
    for r,m in zip(roots,result['root_metrics']):
        if r['split']=='heldout':heldout.append(dict(root=r['id'],state=r['position'],target=m['heldout_mean'],outcomes=m['outcomes'][4:]));continue
        if m['protected_overlap']:continue
        for a,q in [('deterministic-hard',onehot(r['baseline_outcome']).tolist()),('controlled-hard',onehot(m['outcomes'][0]).tolist()),('controlled-soft4',m['fit_mean'])]:pools[a].append(dict(root=r['id'],state=r['position'],family=r['board_family'],source_family=r['source_family'],target=q,eligible_for_training=False))
    refs={}
    for a,pool in pools.items():_write(BASE/(a+'.json'),pool);refs[a]=dict(ref=ref(BASE/(a+'.json')),roots=len(pool))
    _write(BASE/'heldout.json',heldout);_write(BASE/'pools.json',dict(pools=refs,heldout=dict(ref=ref(BASE/'heldout.json'),roots=len(heldout)),purpose='prepared matched short-training candidates, no optimizer executed'))
    print('verified C17',count,'source games and',len(rows),'new continuations')
def export():
    for item in assets.read(BASE/'records.json'):check(item)
    s=assets.read(RUN/'summary.json');s['evidence']=[ref(BASE/n) for n in ('source-protocol.json','population.json','roots.json','records.json','expanded-calibration.json','pools.json','future-eval.json')]+[ref(RUN/'protocol.json'),ref(RUN/'summary.json')];_write(ROOT/'docs/experiments/rl-c17/summary.json',s);print('exported C17')
def main(action):
    global BLOCKED
    if action=='status':print(json.dumps(assets.read(BASE/'status.json') if (BASE/'status.json').exists() else dict(state='idle'),ensure_ascii=False));return
    if action=='pause':BASE.mkdir(parents=True,exist_ok=True);(BASE/'STOP').touch();return
    if action=='verify':verify();return
    if action=='export':export();return
    if action not in ('run','resume'):raise ValueError('run | resume | status | pause | verify | export')
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze C17 before data collection')
    if (RUN/'summary.json').exists():rolls.validate(assets.read(RUN/'protocol.json'),True);print('already verified; no data rerun');return
    b=assets.read(BASE/'source-protocol.json')['binding'] if (BASE/'source-protocol.json').exists() else bind()
    with Session(BASE,digest(b),CFG['seconds']) as lease:
        proto=prepare_history(lease,b)
        if proto is None:return
        roots=run_sources(lease,proto)
        if roots is None:return
        stop_link(RUN);rproto=assets.read(RUN/'protocol.json') if (RUN/'protocol.json').exists() else rollout_protocol(b,roots,proto);configure_rollouts(rproto,roots);rolls.validate(rproto,True);rolls.run(lease)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'status')
