"""Frozen fixed-node C15 batches, complete-game recovery and independent audits."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from multiprocessing.util import Finalize
import multiprocessing as mp,os,random,subprocess,sys,time,json,hashlib
from pathlib import Path
from . import playground_simd as assets
from .c12_session import Session
from .c15_metrics import assignment,family,summarize
from .engine.game import Game,position_hash
from .engine.rules import Position,Move,initial_position,legal_moves,adjudicate
from .engine.verification import replay,independent_moves,independent_play
from .engine.mode_search import ModeSearch
from .engine.profiles import SearchProfile,HASH,digest
from .engine_all_screen import checksum as old_checksum
from .restart_matches import _write
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/experiments/rl-c15/collect.json'
CFG=assets.read(CONFIG);BASE=ROOT/CFG['output'];WIDTH=2*len(CFG['conditions'])
PROTO=None;BLOCKED=set();RUNNERS={};PORTABLE={}
def reference(path):return dict(path=str(path.relative_to(ROOT)),sha256=assets.digest(path.read_bytes()))
def checked(ref):
    path=ROOT/ref['path']
    if not path.resolve().is_relative_to(ROOT) or assets.digest(path.read_bytes())!=ref['sha256']:raise ValueError('input changed: '+ref['path'])
    return path
def sources():return {str(p.relative_to(ROOT)):assets.digest(p.read_bytes()) for p in sorted((ROOT/'src/jungle_nnue').rglob('*.py'))}
def binding():
    if CFG['backend']!=HASH or CFG['training'] or CFG['external_matches']:raise ValueError('C15 scope changed')
    p=assets.frozen_binding(ROOT,HASH,'H0');assets.frozen_binding(ROOT,HASH,'M1')
    identities={n:assets.validate_backend(ROOT,HASH,n) for n in ('H0','M1')}
    return dict(schema='jungle-c15-binding-v1',revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),config=reference(CONFIG),sources=sources(),models=p['models'],unsafe_columns=p['unsafe_columns'],library=p['library'],identities=identities,python=sys.version)
def validate_protocol(proto,runtime):
    b=proto['binding'];checked(b['config'])
    for r in [b['library'],*[r for m in b['models'].values() for r in (m['source'],m['artifact'])],proto['blocked'],proto['book'],proto['holdout'],*proto['history_inputs']]:checked(r)
    if runtime:
        if sources()!=b['sources']:raise ValueError('cannot resume with changed sources')
    else:
        for path,sha in b['sources'].items():
            if assets.digest((ROOT/path).read_bytes())!=sha and assets.digest(subprocess.check_output(['git','show',b['revision']+':'+path],cwd=ROOT))!=sha:raise ValueError('frozen source changed')
def openings(seed,count,blocked,lease,stage):
    chosen=[];seen=set();rejected=[]
    for candidate in range(seed,seed+10000):
        if lease.pulse(stage=stage,openings=len(chosen)):return None
        g=Game(initial_position());rng=random.Random(candidate);oracle=random.Random(candidate)
        for _ in range(CFG['opening_plies']):
            if adjudicate(g.position):break
            move=rng.choice(sorted(legal_moves(g.position)));expected=oracle.choice(sorted(independent_moves(g.position.to_dict())))
            if move.to_list()!=list(expected):raise ValueError('opening oracle differs')
            state=g.position.to_dict();g.push(move)
            if g.position.to_dict()!=independent_play(state,expected):raise ValueError('opening transition differs')
        keys={family(p) for p in g.positions[CFG['public_prefix_plies']+1:]}
        if len(g.moves)==CFG['opening_plies'] and not adjudicate(g.position) and not keys.intersection(blocked|seen):replay(g.to_dict());chosen.append(dict(seed=candidate,log=g.to_dict()));seen.update(keys)
        else:rejected.append(candidate)
        if len(chosen)==count:return dict(games=chosen,rejected_seeds=rejected,public_prefix_plies=CFG['public_prefix_plies'])
    raise ValueError('opening metadata search exhausted')
def prepare(lease,b):
    global PROTO,BLOCKED
    path=BASE/'protocol.json'
    if path.exists():PROTO=assets.read(path);validate_protocol(PROTO,True);BLOCKED=set(assets.read(checked(PROTO['blocked'])));return True
    old_manifest=ROOT/CFG['history_protocol'];old=assets.read(old_manifest);raw_path=checked(old['blocked'])
    if str(raw_path.relative_to(ROOT))!=CFG['history']:raise ValueError('history ancestor differs')
    values=assets.read(raw_path);inputs=[reference(old_manifest),reference(raw_path)];BLOCKED={hashlib.sha256(v.encode()).hexdigest() for v in values};del values
    folder=ROOT/CFG['additional_history'];previous=assets.read(folder/'summary.json');inputs.append(reference(folder/'summary.json'));files=sorted(folder.glob('game-*.json'))
    if len(files)!=previous['raw_games']:raise ValueError('historical game coverage changed')
    bound=assets.digest(old_manifest.read_bytes())
    for j,file in enumerate(files):
        packet=assets.read(file);d=packet['data']
        if old_checksum(d)!=packet['sha256'] or d['binding']!=bound or d['id']!=j:raise ValueError('historical record changed')
        BLOCKED.update(family(Position.from_dict(s)) for s in replay(d['log'])[CFG['public_prefix_plies']+1:]);inputs.append(reference(file))
        if lease.pulse(stage='history',done=j+1,total=len(files)):return False
    holdout=openings(CFG['holdout_seed'],CFG['holdout_families'],BLOCKED,lease,'holdout')
    if holdout is None:return False
    _write(BASE/'holdout.json',holdout);BLOCKED.update(family(Position.from_dict(s)) for g in holdout['games'] for s in replay(g['log'])[CFG['public_prefix_plies']+1:])
    book=openings(CFG['seed'],CFG['families']+CFG['reserve'],BLOCKED,lease,'training_openings')
    if book is None:return False
    _write(BASE/'blocked.json',sorted(BLOCKED));_write(BASE/'openings.json',book)
    PROTO=dict(schema='jungle-c15-protocol-v1',binding=b,history_inputs=inputs,blocked=reference(BASE/'blocked.json'),book=reference(BASE/'openings.json'),holdout=reference(BASE/'holdout.json'),family_encoding='sha256 of normalized board family, counters ignored');_write(path,PROTO);return True
def initialize(queue,proto):
    global PROTO
    os.sched_setaffinity(0,{queue.get()});PROTO=proto;models=[];p=assets.frozen_binding(ROOT,HASH,'H0')
    for name in ('M1','H0'):
        ev=assets.evaluator(ROOT,p,name);models.append(ev);engine=assets.make_searcher(ev,HASH)
        for n in {c[name] for c in CFG['conditions']}:RUNNERS[name,n]=ModeSearch(SearchProfile('collect',HASH,nodes=n),engine,proto['binding']['identities'][name])
    Finalize(None,lambda:[m.close() for m in models],exitpriority=10)
def game_path(index):return BASE/f'game-{index:04}.json'
def load_record(index):
    packet=assets.read(game_path(index));d=packet['data'];k,c,side=assignment(index,CFG)
    if packet['sha256']!=digest(d) or d['id']!=index or d['run']!=digest(PROTO) or not d['complete'] or d['family']!=k or d['condition']!=c['id'] or d['producer_side']!=side:raise ValueError('completed game binding changed')
    return packet
def missing(first,last):
    result=[]
    for i in range(first*WIDTH,last*WIDTH):
        if game_path(i).exists():load_record(i)
        else:result.append(i)
    return result
def play_task(task,annotate=None):
    index,attempt=task;k,c,side=assignment(index,CFG);book=assets.read(checked(PROTO['book']));g=Game.replay(book['games'][k]['log']);turns=[];start=time.perf_counter()
    def partial(kind,error=None):_write(BASE/f'{kind}-game-{index:04}-attempt-{attempt}.json',dict(id=index,run=digest(PROTO),complete=False,error=error,log=g.to_dict(),turns=turns))
    try:
        while not adjudicate(g.position):
            if (BASE/'STOP').exists():partial('paused');return None
            if time.perf_counter()-start>CFG['game_watchdog_seconds']:raise TimeoutError('C15 game watchdog')
            pos=g.position;name='M1' if pos.side==side else 'H0';runner=RUNNERS[name,c[name]];d=runner.decide(pos)['main'];turns.append(dict(actor=name,profile=runner.profile.as_dict(),**d));g.push(Move(*d['result']['move']))
        log=g.to_dict();replay(log);overlap=any(family(p) in BLOCKED for p in g.positions[CFG['public_prefix_plies']+1:]);data=dict(id=index,run=digest(PROTO),complete=True,family=k,condition=c['id'],producer_side=side,opening_seed=book['games'][k]['seed'],log=log,turns=turns,overlap=overlap,elapsed=time.perf_counter()-start,cpu=sorted(os.sched_getaffinity(0)))
        if annotate is not None:data=annotate(data)
        _write(game_path(index),dict(data=data,sha256=digest(data)));return index
    except BaseException as exc:partial('fault',str(exc));raise
def run_batch(lease):
    ctx=mp.get_context('fork');queue=ctx.Queue()
    for core in CFG['cores']:queue.put(core)
    book=assets.read(checked(PROTO['book']));first,last=0,CFG['families']
    with ProcessPoolExecutor(len(CFG['cores']),mp_context=ctx,initializer=initialize,initargs=(queue,PROTO)) as pool:
        try:
            while first<last:
                if last>len(book['games']):raise ValueError('C15 reserve exhausted')
                pending={pool.submit(play_task,(i,lease.attempt)) for i in missing(first,last)}
                while pending:
                    done,pending=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                    for f in done:
                        index=f.result()
                        if index is not None:print('c15 completed',index,flush=True)
                        elif not lease.stop.exists():raise ValueError('unexpected partial game')
                    if lease.pulse(stage='games',done=len(list(BASE.glob('game-*.json'))),total=last*WIDTH):return
                rejected=sum(any(load_record(i)['data']['overlap'] for i in range(k*WIDTH,(k+1)*WIDTH)) for k in range(last));first,last=last,CFG['families']+rejected;lease.pulse(stage='reserves',excluded=rejected,next_total=last*WIDTH)
                if lease.stop.exists():return
        except BaseException:lease.stop.touch();raise
    lease.pulse(stage='played',raw_games=first*WIDTH)
COUNT_KEYS=('turns','repeat','cycle4','nodes','depth','captures','capture_chance','attack','enter','threat','covered','changed','label_win','label_draw','label_loss')
def audit_game(index):
    raw=load_record(index);d=raw['data'];cache=BASE/f'audit-{index:04}.json'
    if cache.exists():
        packet=assets.read(cache)
        if packet['sha256']!=digest(packet['data']) or packet['data']['record_sha256']!=raw['sha256'] or packet['data']['run']!=digest(PROTO):raise ValueError('saved audit changed')
        return packet['data']
    k,c,side=assignment(index,CFG);states=replay(d['log']);book=assets.read(checked(PROTO['book']));opening=book['games'][k]['log'];off=CFG['opening_plies']
    if d['log']['initial']!=opening['initial'] or d['log']['moves'][:off]!=opening['moves'] or not d['log']['result'] or len(d['turns'])!=len(states)-1-off:raise ValueError('game opening or completeness')
    if len(d['cpu'])!=1 or d['cpu'][0] not in CFG['cores']:raise ValueError('worker core changed')
    counts=Counter({key:0 for key in COUNT_KEYS});seen=set();roots=[];state_keys=[];anchor=None;outcome=side*d['log']['result']['winner']
    for j,t in enumerate(d['turns'],off):
        state=states[j];name='M1' if state['side']==side else 'H0';profile=SearchProfile('collect',HASH,nodes=c[name])
        if t['actor']!=name or t['profile']!=profile.as_dict():raise ValueError('actor or budget changed')
        identity=PROTO['binding']['identities'][name];safe=512-len(PROTO['binding']['unsafe_columns'][name]);assets.audit_bound(state,t,profile.limits,PORTABLE[name],identity,safe);r=t['result']
        if r['move']!=d['log']['moves'][j]['move'] or r['stop_reason'] in ('time_budget','time_managed'):raise ValueError('actual move or collection clock')
        if name!='M1':continue
        pos=Position.from_dict(state);key=family(pos);complete=position_hash(pos);roots.append(key);state_keys.append(complete)
        if anchor is None:anchor=dict(position=state,state_sha256=complete,family=key,target_kind='single_policy_MC',outcome=outcome,eligible_for_training=False)
        board=tuple(state['board']);counts['turns']+=1;counts['repeat']+=board in seen;seen.add(board);counts['cycle4']+=j>=off+4 and state['board']==states[j-4]['board'];counts['nodes']+=r['nodes'];counts['depth']+=r['completed_depth'];counts['captures']+=board[r['move'][1]]!=0
        moves=independent_moves(state);den=3 if side==1 else 59;counts['capture_chance']+=any(board[b]!=0 for _,b in moves);counts['attack']+=any(b==den for _,b in moves);counts['enter']+=r['move'][1]==den;counts['threat']+=any(b==62-den for _,b in independent_moves(dict(state,side=-side)))
        short=[it for it in r['iterations'] if it['cumulative_nodes']<=768]
        if short:counts['covered']+=1;counts['changed']+=short[-1]['move']!=r['move']
        counts['label_win' if outcome==1 else 'label_draw' if not outcome else 'label_loss']+=1
    overlap=any(family(Position.from_dict(s)) in BLOCKED for s in states[CFG['public_prefix_plies']+1:])
    if overlap!=d['overlap']:raise ValueError('historical overlap changed')
    result=dict(id=index,run=digest(PROTO),record_sha256=raw['sha256'],family=k,condition=c['id'],side=side,outcome=outcome,reason=d['log']['result']['reason'],overlap=overlap,elapsed=d['elapsed'],counts=dict(counts),roots=roots,state_keys=state_keys,anchor=anchor);_write(cache,dict(data=result,sha256=digest(result)));return result
def initialize_audit(queue):os.sched_setaffinity(0,{queue.get()})
def verify():
    global PROTO,BLOCKED,PORTABLE
    PROTO=assets.read(BASE/'protocol.json');validate_protocol(PROTO,False);BLOCKED=set(assets.read(checked(PROTO['blocked'])));state=assets.read(BASE/'status.json')
    if state['state']!='completed' or state['identity']!=digest(PROTO['binding']):raise ValueError('collection not complete')
    for name,m in PROTO['binding']['models'].items():PORTABLE[name]=assets.portable_model(str(ROOT),m['source']['path'],m['source']['sha256'])
    files=sorted(BASE.glob('game-*.json'));n=len(files)
    if n%WIDTH or [p.name for p in files]!=[game_path(i).name for i in range(n)]:raise ValueError('raw schedule incomplete')
    ctx=mp.get_context('fork');queue=ctx.Queue()
    for core in CFG['cores']:queue.put(core)
    with ProcessPoolExecutor(len(CFG['cores']),mp_context=ctx,initializer=initialize_audit,initargs=(queue,)) as pool:
        rows=[]
        for row in pool.map(audit_game,range(n),chunksize=1):rows.append(row);print('c15 audited',row['id'],flush=True)
    result=summarize(rows,CFG);result.update(schema='jungle-c15-summary-v1',run=digest(PROTO),record_date=CFG['record_date'],activity_seconds=state['used'],training=False,external_matches=False,valid_M1_decisions=sum(r['counts']['turns'] for r in rows if r['family'] in result['accepted_families']),raw_audited_games=n)
    _write(BASE/'records.json',[reference(p) for p in files]+[reference(BASE/f'audit-{i:04}.json') for i in range(n)])
    _write(BASE/'anchors.json',[dict(id=r['id'],condition=r['condition'],producer_side=r['side'],**r['anchor']) for r in rows if r['family'] in result['accepted_families'] and r['anchor'] is not None])
    dest=BASE/'summary.json'
    if dest.exists() and assets.read(dest)!=result:raise ValueError('saved aggregation changed')
    if not dest.exists():_write(dest,result)
    print('verified C15',n,'raw games',result['valid_games'],'valid games',flush=True)
def export():
    global PROTO
    PROTO=assets.read(BASE/'protocol.json');validate_protocol(PROTO,False);s=assets.read(BASE/'summary.json')
    for r in assets.read(BASE/'records.json'):checked(r)
    s.update(evidence=[reference(BASE/name) for name in ('protocol.json','summary.json','records.json','anchors.json')]);_write(ROOT/'docs/experiments/rl-c15/summary.json',s);print('exported C15 summary')
def main(action):
    if action=='status':print(json.dumps(assets.read(BASE/'status.json') if (BASE/'status.json').exists() else dict(state='idle'),ensure_ascii=False));return
    if action=='pause':BASE.mkdir(parents=True,exist_ok=True);(BASE/'STOP').touch();return
    if action=='verify':verify();return
    if action=='export':export();return
    if action not in ('run','resume'):raise ValueError('run | resume | status | pause | verify | export')
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise ValueError('freeze C15 before collection')
    if (BASE/'summary.json').exists():validate_protocol(assets.read(BASE/'protocol.json'),True);print('already verified; no games rerun');return
    b=assets.read(BASE/'protocol.json')['binding'] if (BASE/'protocol.json').exists() else binding()
    if (BASE/'protocol.json').exists():validate_protocol(assets.read(BASE/'protocol.json'),True)
    with Session(BASE,digest(b),CFG['seconds']) as lease:
        if prepare(lease,b):run_batch(lease)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'status')
