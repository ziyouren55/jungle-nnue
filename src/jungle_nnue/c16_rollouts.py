"""C16 complete-root controlled repetitions; deterministic controls reuse C15."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from multiprocessing.util import Finalize
import multiprocessing as mp,os,subprocess,sys,time,json
from pathlib import Path
from . import c15_collect as prior,playground_simd as assets
from .c16_policy import POLICY,select,prefix,summarize
from .c12_session import Session
from .engine.game import Game,position_hash
from .engine.rules import Position,Move,adjudicate,play
from .engine.verification import replay,independent_moves,independent_play
from .engine.mode_search import ModeSearch
from .engine.profiles import SearchProfile,HASH,digest
from .restart_matches import _write
ROOT=prior.ROOT;CONFIG=ROOT/'configs/experiments/rl-c16/continuations.json';CFG=assets.read(CONFIG);BASE=ROOT/CFG['output'];SOURCE=ROOT/CFG['source']
PROTO=None;ROOTS=[];BLOCKED=set();ENGINES={};RUNNERS={};PORTABLE={}
PROFILE=SearchProfile('collect',HASH,nodes=CFG['nodes'])
def ref(path):return prior.reference(path)
def checked(item):return prior.checked(item)
def make_binding():
    if CFG['backend']!=HASH or CFG['nodes']!=3072 or CFG['replicates']!=8 or CFG['fit_replicates']!=4 or CFG['training'] or CFG['external_matches']:raise ValueError('C16 scope changed')
    b=prior.binding();b.update(schema='jungle-c16-binding-v1',config=ref(CONFIG),policy=POLICY,profile=PROFILE.as_dict());return b
def validate(proto,runtime=False):
    b=proto['binding']
    for item in [b['config'],b['library'],proto['roots'],proto['blocked'],*[x for m in b['models'].values() for x in (m['source'],m['artifact'])],*proto['inputs']]:checked(item)
    if runtime:
        if prior.sources()!=b['sources']:raise ValueError('changed C16 sources')
    else:
        for path,sha in b['sources'].items():
            if assets.digest((ROOT/path).read_bytes())!=sha and assets.digest(subprocess.check_output(['git','show',b['revision']+':'+path],cwd=ROOT))!=sha:raise ValueError('frozen C16 source changed')
def prepare(b,lease=None):
    global PROTO,ROOTS,BLOCKED
    dest=BASE/'protocol.json'
    if dest.exists():PROTO=assets.read(dest);validate(PROTO,True);ROOTS=assets.read(checked(PROTO['roots']));BLOCKED=set(assets.read(checked(PROTO['blocked'])));return True
    if lease is not None and lease.pulse(stage='source_binding'):return False
    receipt=assets.read(ROOT/CFG['source_receipt'])
    for item in receipt['evidence']:checked(item)
    old=assets.read(SOURCE/'protocol.json');prior.validate_protocol(old,False)
    if old['binding']['models']!=b['models'] or old['binding']['library']!=b['library']:raise ValueError('C15/C16 model or library differs')
    anchors=assets.read(SOURCE/'anchors.json');lookup={};base=[]
    for a in anchors:
        if a['condition'] in ('768-3072','3072-3072','8192-3072'):
            key=(a['state_sha256'],a['condition'])
            if key in lookup:raise ValueError('duplicate exact source root')
            lookup[key]=a
        if a['condition']=='3072-3072':base.append(a)
    if len(base)!=CFG['roots']:raise ValueError('C16 source population differs')
    index={r['path']:r for r in assets.read(SOURCE/'records.json')};inputs={str(p.relative_to(ROOT)):ref(p) for p in (ROOT/CFG['source_receipt'],SOURCE/'protocol.json',SOURCE/'summary.json',SOURCE/'records.json',SOURCE/'anchors.json')};ROOTS=[]
    for number,a in enumerate(sorted(base,key=lambda a:a['id'])):
        if lease is not None and lease.pulse(stage='source_roots',done=number,total=len(base)):return False
        game=SOURCE/f"game-{a['id']:04}.json";rawref=index[str(game.relative_to(ROOT))];packet=assets.read(checked(rawref));d=packet['data'];audit=SOURCE/f"audit-{a['id']:04}.json";auditref=index[str(audit.relative_to(ROOT))];cached=assets.read(checked(auditref))
        if digest(d)!=packet['sha256'] or d['run']!=digest(old) or cached['data']['record_sha256']!=packet['sha256'] or d['condition']!='3072-3072' or d['producer_side']!=a['position']['side']:raise ValueError('source control binding')
        history,offset=prefix(d['log'],d['turns'],a);trajectory=digest([r['move'] for r in d['log']['moves'][offset:]]);outcome=d['log']['result']['winner']*d['producer_side']
        if outcome!=a['outcome']:raise ValueError('source control label')
        old_labels={}
        for condition in ('768-3072','3072-3072','8192-3072'):
            item=lookup[a['state_sha256'],condition];file=SOURCE/f"game-{item['id']:04}.json";file_ref=index[str(file.relative_to(ROOT))];p=assets.read(checked(file_ref));g=p['data']
            if digest(g)!=p['sha256'] or g['run']!=digest(old) or g['condition']!=condition or g['log']['result']['winner']*g['producer_side']!=item['outcome']:raise ValueError('historical policy label binding')
            old_labels[condition]=dict(outcome=item['outcome'],source=file_ref);inputs[file_ref['path']]=file_ref
        inputs[rawref['path']]=rawref;inputs[auditref['path']]=auditref
        ROOTS.append(dict(id=number,family=d['family'],producer_side=d['producer_side'],position=a['position'],state_sha256=a['state_sha256'],history=history,offset=offset,source_game=rawref,source_audit=auditref,baseline_outcome=outcome,baseline_trajectory=trajectory,historical_labels=old_labels,eligible_for_training=False))
    _write(BASE/'roots.json',ROOTS);PROTO=dict(schema='jungle-c16-protocol-v1',binding=b,roots=ref(BASE/'roots.json'),blocked=old['blocked'],inputs=list(inputs.values()),reuse='64 deterministic C15 baseline suffixes; old budget labels are different policies',isolation='keep all diagnostic roots; flag any trajectory touching protection, do not train')
    _write(dest,PROTO);BLOCKED=set(assets.read(checked(PROTO['blocked'])));return True
def initialize(queue,proto,roots):
    global PROTO,ROOTS
    os.sched_setaffinity(0,{queue.get()});PROTO=proto;ROOTS=roots;p=assets.frozen_binding(ROOT,HASH,'H0');models=[]
    for name in ('M1','H0'):
        ev=assets.evaluator(ROOT,p,name);models.append(ev);ENGINES[name]=assets.make_searcher(ev,HASH);RUNNERS[name]=ModeSearch(PROFILE,ENGINES[name],proto['binding']['identities'][name])
    Finalize(None,lambda:[m.close() for m in models],exitpriority=10)
def step(position,name,case,offset):
    main=RUNNERS[name].decide(position)['main']
    def probe(child,limits,index):
        limits=dict(limits,tt_capacity=50000);before=time.perf_counter();r=ENGINES[name].search(child,**limits).to_dict();return dict(result=r,elapsed=time.perf_counter()-before,native_identity=ENGINES[name].identity,limits=limits,position_sha256=position_hash(child))
    move,extra=select(position,main['result'],case,offset,probe,CFG)
    return dict(actor=name,main=main,move=list(move),exploration=extra)
def case_path(index):return BASE/f'case-{index:04}.json'
def load(index):
    packet=assets.read(case_path(index));d=packet['data'];root,rep=divmod(index,CFG['replicates'])
    if digest(d)!=packet['sha256'] or d['id']!=index or d['root']!=root or d['replicate']!=rep or d['run']!=digest(PROTO) or not d['complete']:raise ValueError('completed continuation changed')
    return packet
def missing():
    ids=[]
    for index in range(len(ROOTS)*CFG['replicates']):
        if case_path(index).exists():load(index)
        else:ids.append(index)
    return ids
def play_case(task):
    index,attempt=task;root_id,rep=divmod(index,CFG['replicates']);root=ROOTS[root_id];g=Game.replay(root['history']);turns=[];start=time.perf_counter()
    def partial(kind,error=None):_write(BASE/f'{kind}-case-{index:04}-attempt-{attempt}.json',dict(id=index,run=digest(PROTO),complete=False,error=error,log=g.to_dict(),turns=turns))
    try:
        while not adjudicate(g.position):
            if (BASE/'STOP').exists():partial('paused');return None
            if time.perf_counter()-start>CFG['game_watchdog_seconds']:raise TimeoutError('C16 continuation watchdog')
            name='M1' if g.position.side==root['producer_side'] else 'H0';turn=step(g.position,name,index,len(turns));turns.append(turn);g.push(Move(*turn['move']))
        log=g.to_dict();replay(log);overlap=any(prior.family(p) in BLOCKED for p in g.positions[root['offset']+1:]);d=dict(id=index,run=digest(PROTO),root=root_id,replicate=rep,complete=True,policy=POLICY,root_sha256=root['state_sha256'],log=log,turns=turns,outcome=log['result']['winner']*root['producer_side'],protected_overlap=overlap,elapsed=time.perf_counter()-start,cpu=sorted(os.sched_getaffinity(0)));_write(case_path(index),dict(data=d,sha256=digest(d)));return index
    except BaseException as exc:partial('fault',str(exc));raise
def run(lease):
    ctx=mp.get_context('fork');queue=ctx.Queue()
    for core in CFG['cores']:queue.put(core)
    with ProcessPoolExecutor(len(CFG['cores']),mp_context=ctx,initializer=initialize,initargs=(queue,PROTO,ROOTS)) as pool:
        pending={pool.submit(play_case,(i,lease.attempt)) for i in missing()}
        try:
            while pending:
                done,pending=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                for f in done:
                    index=f.result()
                    if index is not None:print('c16 completed',index,flush=True)
                    elif not lease.stop.exists():raise ValueError('unrequested partial continuation')
                if lease.pulse(stage='continuations',done=len(list(BASE.glob('case-*.json'))),total=len(ROOTS)*CFG['replicates']):return
        except BaseException:lease.stop.touch();raise
    lease.pulse(stage='played',done=len(ROOTS)*CFG['replicates'])
def audit_probe(state,d,limits,name):
    identity=PROTO['binding']['identities'][name]
    if d['native_identity']!=identity or d['limits']!=limits or d['position_sha256']!=position_hash(Position.from_dict(state)):raise ValueError('probe state/model/budget changed')
    r=d['result']
    if not r['completed_depth']:
        if r['stop_reason']!='node_budget' or r['nodes']!=limits['max_nodes'] or not r['root_restored'] or r['iterations'] or r['value'] is not None or not 0<=r['seconds']<=d['elapsed']<30 or tuple(r['move']) not in independent_moves(state):raise ValueError('invalid zero-complete probe')
    else:assets.audit_bound(state,d,limits,PORTABLE[name],identity,512-len(PROTO['binding']['unsafe_columns'][name]))
def audit_case(index):
    packet=load(index);d=packet['data'];cache=BASE/f'audit-{index:04}.json'
    if cache.exists():
        saved=assets.read(cache)
        if saved['sha256']!=digest(saved['data']) or saved['data']['record_sha256']!=packet['sha256'] or saved['data']['run']!=digest(PROTO):raise ValueError('cached continuation audit changed')
        return saved['data']
    root=ROOTS[d['root']];states=replay(d['log']);off=root['offset']
    if d['policy']!=POLICY or d['root_sha256']!=root['state_sha256'] or d['log']['initial']!=root['history']['initial'] or d['log']['moves'][:off]!=root['history']['moves'] or states[off]!=root['position'] or not d['log']['result'] or len(d['turns'])!=len(states)-1-off:raise ValueError('continuation prefix/root/completeness')
    if len(d['cpu'])!=1 or d['cpu'][0] not in CFG['cores']:raise ValueError('continuation CPU')
    counts=dict(decisions=len(d['turns']),interventions=0,main_nodes=0,probe_nodes=0,probe_calls=0,eligible=0,zero_probes=0)
    for offset,t in enumerate(d['turns']):
        state=states[off+offset];name='M1' if state['side']==root['producer_side'] else 'H0';identity=PROTO['binding']['identities'][name];main=t['main'];r=main['result']
        if t['actor']!=name:raise ValueError('continuation actor')
        assets.audit_bound(state,main,PROFILE.limits,PORTABLE[name],identity,512-len(PROTO['binding']['unsafe_columns'][name]));counts['main_nodes']+=r['nodes']
        probes=t['exploration'].get('probes',[]);used=[]
        def probe(child,limits,k):
            if k>=len(probes):raise ValueError('missing saved probe')
            limits=dict(limits,tt_capacity=50000);expected=independent_play(state,r['move'] if k==0 else t['exploration']['alt'])
            if child.to_dict()!=expected:raise ValueError('probe transition')
            value=probes[k];audit_probe(expected,value,limits,name);used.append(k);counts['probe_nodes']+=value['result']['nodes'];counts['zero_probes']+=not value['result']['completed_depth'];return value
        move,extra=select(Position.from_dict(state),r,index,offset,probe,CFG)
        if len(used)!=len(probes) or extra!=t['exploration'] or list(move)!=t['move'] or t['move']!=d['log']['moves'][off+offset]['move']:raise ValueError('controlled policy replay/actual move')
        counts['probe_calls']+=len(probes);counts['eligible']+=extra.get('probability',0)>0;counts['interventions']+=list(move)!=r['move']
    outcome=d['log']['result']['winner']*root['producer_side'];overlap=any(prior.family(Position.from_dict(s)) in BLOCKED for s in states[off+1:])
    if outcome!=d['outcome'] or overlap!=d['protected_overlap']:raise ValueError('continuation outcome/isolation')
    row=dict(id=index,root=d['root'],replicate=d['replicate'],run=digest(PROTO),record_sha256=packet['sha256'],outcome=outcome,protected_overlap=overlap,trajectory=digest([r['move'] for r in d['log']['moves'][off:]]),elapsed=d['elapsed'],**counts);_write(cache,dict(data=row,sha256=digest(row)));return row
def init_audit(queue):os.sched_setaffinity(0,{queue.get()})
def verify():
    global PROTO,ROOTS,BLOCKED,PORTABLE
    PROTO=assets.read(BASE/'protocol.json');validate(PROTO);ROOTS=assets.read(checked(PROTO['roots']));BLOCKED=set(assets.read(checked(PROTO['blocked'])));status=assets.read(BASE/'status.json')
    if status['state']!='completed' or status['identity']!=digest(PROTO['binding']):raise ValueError('incomplete C16 activity')
    files=sorted(BASE.glob('case-*.json'));n=len(ROOTS)*CFG['replicates']
    if [p.name for p in files]!=[case_path(i).name for i in range(n)]:raise ValueError('continuation coverage')
    for name,m in PROTO['binding']['models'].items():PORTABLE[name]=assets.portable_model(str(ROOT),m['source']['path'],m['source']['sha256'])
    ctx=mp.get_context('fork');queue=ctx.Queue()
    for core in CFG['cores']:queue.put(core)
    with ProcessPoolExecutor(len(CFG['cores']),mp_context=ctx,initializer=init_audit,initargs=(queue,)) as pool:
        rows=[]
        for row in pool.map(audit_case,range(n),chunksize=1):rows.append(row);print('c16 audited',row['id'],flush=True)
    result=summarize(rows,ROOTS,CFG);result.update(schema='jungle-c16-summary-v1',run=digest(PROTO),record_date=CFG['record_date'],activity_seconds=status['used'],zero_probes=sum(r['zero_probes'] for r in rows),eligible_decisions=sum(r['eligible'] for r in rows));dest=BASE/'summary.json'
    if dest.exists() and assets.read(dest)!=result:raise ValueError('C16 aggregation changed')
    if not dest.exists():_write(dest,result)
    _write(BASE/'records.json',[ref(p) for p in files]+[ref(BASE/f'audit-{i:04}.json') for i in range(n)]);print('verified C16',n,'new rollouts and 64 reused controls')
def export():
    proto=assets.read(BASE/'protocol.json');validate(proto)
    for item in assets.read(BASE/'records.json'):checked(item)
    s=assets.read(BASE/'summary.json');s['evidence']=[ref(BASE/name) for name in ('protocol.json','roots.json','records.json','summary.json')];_write(ROOT/'docs/experiments/rl-c16/summary.json',s);print('exported C16')
def main(action):
    if action=='status':print(json.dumps(assets.read(BASE/'status.json') if (BASE/'status.json').exists() else dict(state='idle'),ensure_ascii=False));return
    if action=='pause':BASE.mkdir(parents=True,exist_ok=True);(BASE/'STOP').touch();return
    if action=='verify':verify();return
    if action=='export':export();return
    if action not in ('run','resume'):raise ValueError('run | resume | status | pause | verify | export')
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze C16 before rollouts')
    if (BASE/'summary.json').exists():validate(assets.read(BASE/'protocol.json'),True);print('already verified; no rollouts rerun');return
    b=assets.read(BASE/'protocol.json')['binding'] if (BASE/'protocol.json').exists() else make_binding()
    with Session(BASE,digest(b),CFG['seconds']) as lease:
        if prepare(b,lease):run(lease)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'status')
