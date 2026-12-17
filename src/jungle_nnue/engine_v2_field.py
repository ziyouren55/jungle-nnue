"""V2 H0/M1 paired evaluation with a separate fixed-visit CUDA opponent."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import nullcontext
from multiprocessing.util import Finalize
import multiprocessing as mp
import os
import subprocess
import sys
import time

from .engine_v2_screen import (BINARY, TIER, RUNS, TRIAL, ROOT, read, require,
    fingerprint, start_lane, Game, Move, Position, adjudicate, replay, Misty, fen,
    parse_reply, make_openings, _family, _write, _binding, Session)
from .data.teacher_session import TeacherSession
from .dandelion_matches import request_for, result_for
from .engine.teacher_v2 import audit
from .data.development import sha256_file

CFG = read(ROOT/'configs/experiments/engine-search/v2-field.json')
BASE = RUNS/'v2-field-v1'
LIMIT = dict(time_limit=CFG['seconds_per_move'])
DROOT = ROOT/'artifacts/worktrees/wsl-dandelion-t100'
TEACHER = read(DROOT/'configs/experiments/teacher-cuda-dev-v1.json')
BUILD = DROOT/TEACHER['output']/'build.json'
PAIRS = [('M1','H0'), ('M1','misty'), ('H0','misty'), ('M1','D10'), ('H0','D10')]
VECTOR = __name__ == '__main__' and sys.argv[2:] == ['--vector']
if VECTOR:
    BASE = RUNS/'v2-vector-field-v1'
    CFG = dict(CFG, seed=74180000, reserve=12)
    PAIRS = [('new','old'), ('new','misty'), ('old','misty'), ('new','D10'), ('old','D10')]
WIDTH = 2*len(PAIRS)
teacher = None
schedule = None
clock_policy = None


def setup():
    global protocol, searchers, portable, binary, protocols
    protocol = read(RUNS/'simd-v2/protocol.json')
    for name, ref in protocol['models'].items():
        require(ref['source']==read(RUNS/'e0-v1/cases.json')['players'][name], 'model')
        _binding(ROOT,ref['source'])
        _binding(ROOT,ref['artifact'])
    for key in ('library','baseline_library'):
        _binding(ROOT,protocol[key])
    binary = _binding(ROOT,BINARY)
    if VECTOR:
        summary = read(ROOT/'docs/experiments/engine-search-v1/v2-vector-summary.json')
        require(sha256_file(RUNS/'simd-v2/protocol.json')==summary['protocol'], 'old protocol')
        candidate = dict(path='artifacts/runs/engine-search/v2-vector-v1/both/libjungle_simd_direct_den_history_acc_f64.so',
                         sha256=summary['libraries']['both'])
        _binding(ROOT,candidate)
        protocols, searchers, portable = {}, {}, {}
        for name, library in [('old',protocol['library']), ('new',candidate)]:
            spec = dict(protocol, library=library, models={name:protocol['models']['M1']},
                        unsafe_columns={name:protocol['unsafe_columns']['M1']})
            protocols[name] = spec
            _, engines, refs, _ = TRIAL.load(spec)
            searchers.update(engines)
            portable.update(refs)
    else:
        _,searchers,portable,_ = TRIAL.load(protocol)
        protocols = {name:protocol for name in searchers}
    require(all(s.identity['simd_backend']=='avx2' for s in searchers.values()),'AVX2')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=DROOT,text=True).strip()
            ==CFG['teacher_revision'],'teacher checkout')
    _binding(DROOT,TEACHER['model'])
    require(sha256_file(DROOT/read(BUILD)['binary'])==read(BUILD)['binary_sha256'],'teacher')


def openings():
    if VECTOR:
        prior = RUNS.parent/'rl-c14/eval-v1'
        dest = BASE/'blocked.json'
        if dest.exists():
            history = set(read(dest))
        else:
            require(sha256_file(prior/'blocked.json')==read(prior/'protocol.json')['history'],'C14 history')
            history = set(read(prior/'blocked.json'))
            for folder in (prior,RUNS/'v2-field-v1'):
                for file in sorted(folder.glob('game-*.json')):
                    log = read(file)['data']['log']
                    history.update(_family(Position.from_dict(s)) for s in replay(log)[9:])
            BASE.mkdir(exist_ok=True)
            _write(dest,sorted(history))
        games = make_openings(dict(opening_seed=CFG['seed'], opening_plies=16,
                                   opening_count=CFG['families']+CFG['reserve']),history)['games']
        return games, history
    prior = RUNS/'e6-h0-v1'
    history = set(read(prior/'blocked.json'))
    for folder in (prior,RUNS/'e6-m1-v1',RUNS/'v2-baseline-v1'):
        previous = (read(folder/'openings.json')['games'] if (folder/'openings.json').exists()
                    else read(folder/'protocol.json')['openings'])
        for item in previous:
            history.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
        for path in sorted(folder.glob('game-*.json')):
            item = read(path)
            history.update(_family(Position.from_dict(s)) for s in replay(item.get('data',item)['log'])[9:])
    games = make_openings(dict(opening_seed=CFG['seed'], opening_plies=16,
                               opening_count=CFG['families']+CFG['reserve']), history)['games']
    return games, history


def limits(i):
    return LIMIT if schedule is None else dict(time_limit=schedule[i]['ms']/1000)


def budget(i, actor, turns):
    if clock_policy:
        return clock_policy(schedule[i], actor, turns)
    return TIER if actor=='misty' else limits(i)


def sides(i):
    if schedule is not None:
        return tuple(schedule[i]['seats'])
    pair = PAIRS[i%WIDTH//2]
    return pair if (i+i//WIDTH)%2==0 else pair[::-1]


def path(i):
    return BASE/f'game-{i:03}.json'


def ask(game,i,j):
    global teacher
    if teacher is None:
        teacher = TeacherSession(DROOT,TEACHER,BASE/f'cuda-{time.time_ns()}',time.perf_counter()+90)
        Finalize(None,teacher.close,exitpriority=10)
    req = request_for(game.to_dict(),f'field-{i}-{j}',10)
    start = time.perf_counter()
    teacher.deadline = start+90
    answer = teacher.ask(req,independent=True)
    return dict(response=answer,seconds=time.perf_counter()-start,move=answer['chosen_move'])


def play(i):
    players = sides(i)
    game = Game.replay(book[i//WIDTH]['log'])
    turns = []
    err = BASE/f'misty-{i}-{time.time_ns()}.stderr'
    resign = None
    with (Misty(binary,err) if 'misty' in players else nullcontext()) as m:
        while adjudicate(game.position) is None:
            if (BASE/'STOP').exists():
                return
            p = game.position
            actor = players[int(p.side==-1)]
            if actor=='misty':
                d = dict(result=m.choose(p,budget(i,actor,turns)))
            elif actor=='D10':
                d = dict(result=ask(game,i,len(turns)))
                if d['result']['response']['action']['kind']=='surrender':
                    resign = dict(side=p.side)
            else:
                d = TRIAL.measure(p,None,searchers[actor],'simd-native',budget(i,actor,turns))
                d['arm'] = 'simd-native'
            turns.append(dict(actor=actor,**d))
            if resign:
                break
            game.push(Move(*d['result']['move']))
        log = game.to_dict()
        item = dict(run=identity,id=i,sides=list(players),log=log,turns=turns,
                    outcome=result_for(log,resign),resign=resign,
                    handshake=m.handshake if m else [],cpu=sorted(os.sched_getaffinity(0)))
    item['overlap'] = check(item,i,False)
    _write(path(i),dict(data=item,sha256=fingerprint(item)))
    return i


def check(item,i,full):
    log = item['log']
    opening = book[i//WIDTH]['log']
    off = len(opening['moves'])
    states = replay(log)
    require(item['run']==identity and item['id']==i and item['sides']==list(sides(i))
            and log['initial']==opening['initial'] and log['moves'][:off]==opening['moves']
            and item['outcome'] and item['outcome']==result_for(log,item['resign'])
            and len(item['turns'])==len(states)-1-off+int(bool(item['resign'])), 'game binding')
    if 'misty' in sides(i):
        require('id name MistyJungle 0.0.7' in item['handshake'], 'wrong opponent')
    for j,d in enumerate(item['turns'],off):
        state = states[j]
        p = Position.from_dict(state)
        r = d['result']
        actor = sides(i)[int(p.side==-1)]
        end = j==len(log['moves'])
        require(d['actor']==actor and 0<=r['seconds']<90 and (not end or actor=='D10')
                and (end or r['move']==log['moves'][j]['move']), 'bad turn')
        if actor=='D10':
            answer = r['response']
            require((answer['action']['kind']=='surrender')==end and r['move']==answer['chosen_move'],
                    'teacher action')
            if full:
                req = request_for(dict(initial=log['initial'],moves=log['moves'][:j]),f'field-{i}-{j-off}',10)
                audit(req,answer,independent=True)
        elif actor=='misty':
            tier = budget(i,actor,item['turns'][:j-off])
            parsed = parse_reply(r['response_lines'],p,tier)
            command = "go depth {depth} movetime {movetime} nodes {nodes} noise 0 seed 1729".format(**tier)
            require(all(r[k]==v for k,v in parsed.items()) and r['request_fen']==fen(p)
                    and r['request_go']==command
                    and r['reps_supplied'] is False, 'bad Misty reply')
        else:
            require(d['arm']=='simd-native' and r['completed_depth']>0 and
                    d['native_identity']==searchers[actor].identity,'bad SIMD identity or depth')
            if full:
                TRIAL.audit_decision(state,d,budget(i,actor,item['turns'][:j-off]),portable[actor],protocols[actor],name=actor)
    return any(_family(Position.from_dict(s)) in blocked for s in states[9:])


def load(i):
    rec = read(path(i))
    item = rec['data']
    require(fingerprint(item)==rec['sha256'] and item['run']==identity and item['id']==i,'binding')
    return item


def pool(ctx,cores):
    queue = ctx.Queue()
    for core in cores:
        queue.put(core)
    return ProcessPoolExecutor(len(cores),mp_context=ctx,initializer=start_lane,initargs=(queue,))


def run(lease):
    ctx = mp.get_context('fork')
    with pool(ctx,CFG['cores']) as cpu, pool(ctx,CFG['gpu_cores']) as gpu:
        start,end = 0,CFG['families']
        while start<end:
            require(end<=len(book),'reserves exhausted')
            pending = {(gpu if 'D10' in sides(i) else cpu).submit(play,i)
                       for i in range(start*WIDTH,end*WIDTH) if not path(i).exists()}
            try:
                while pending:
                    done,pending = wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                    ids = [int(x.stem.split('-')[1]) for x in BASE.glob('game-*.json')]
                    if lease.pulse(stage='games',done=len(ids),total=end*WIDTH,
                                   d10=sum('D10' in sides(i) for i in ids)):
                        return
                accepted = [k for k in range(end) if not any(load(i)['overlap']
                            for i in range(k*WIDTH,(k+1)*WIDTH))]
                start,end = end,end+CFG['families']-len(accepted)
            except BaseException:
                lease.stop.touch()
                raise
    _write(BASE/'accepted.json',accepted)
    lease.pulse(stage='played')


def verify(i):
    item = load(i)
    require(check(item,i,True)==item['overlap'],'overlap')
    return len(item['turns']), item['overlap']


def main(action):
    global identity, book, blocked
    if action=='pause':
        (BASE/'STOP').touch()
        return
    if action=='status':
        print(read(BASE/'status.json') if (BASE/'status.json').exists() else 'idle')
        return
    require(action in ('run','smoke','verify'), 'action')
    setup()
    if action=='smoke':
        BASE.mkdir(exist_ok=True)
        g = Game.replay(read(RUNS/'v2-baseline-v1/protocol.json')['openings'][0]['log'])
        for name,s in searchers.items():
            d = TRIAL.measure(g.position,None,s,'simd-native',LIMIT)
            TRIAL.audit_decision(g.position.to_dict(),dict(arm='simd-native',**d),LIMIT,
                                 portable[name],protocols[name],name=name)
            print(name,d['result']['completed_depth'])
        print(ask(g,-1,0)['move'])
        return
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),'dirty checkout')
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    book,blocked = openings()
    binding = dict(revision=revision,config=CFG,openings=book,misty=BINARY,tier=TIER,
                   teacher=TEACHER,build=sha256_file(BUILD),pairs=PAIRS,
                   models=protocol['models'],library=protocol['library'],python=sys.version)
    if VECTOR:
        binding.update(models={name:p['models'][name] for name,p in protocols.items()},
                       libraries={name:p['library'] for name,p in protocols.items()},
                       history=sha256_file(BASE/'blocked.json'))
    identity = fingerprint(binding)
    dest = BASE/'protocol.json'
    if dest.exists():
        require(fingerprint(read(dest))==identity,'protocol changed')
    if action=='run':
        with Session(BASE,identity,CFG['seconds']) as lease:
            if not dest.exists():
                _write(dest,binding)
            run(lease)
    else:
        require(dest.exists() and read(BASE/'status.json')['state']=='completed','incomplete')
        n = len(list(BASE.glob('game-*.json')))
        with mp.get_context('fork').Pool(10) as workers:
            rows = workers.map(verify,range(n),chunksize=1)
        valid = [k for k in range(n//WIDTH) if not any(x[1] for x in rows[k*WIDTH:(k+1)*WIDTH])]
        require(n%WIDTH==0 and valid==read(BASE/'accepted.json') and len(valid)==CFG['families'],'pairing')
        print('verified',n,'games',sum(x[0] for x in rows),'decisions')


if __name__=='__main__':
    require(len(sys.argv)==2 or VECTOR, 'unexpected field option')
    main(sys.argv[1])
