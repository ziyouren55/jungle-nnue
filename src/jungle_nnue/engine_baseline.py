"""Frozen engine validation, self-control and repeatable CPU measurements."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
from statistics import median, mean
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

from .c12_session import Session
from .c3_rollouts import evaluators, read
from .data.development import sha256_file
from .data.supervision_study import committed_config
from .engine.benchmark import audit, decide, inspect_state, paths, require, signature, verify_game
from .engine.game import Game
from .engine.native_misty import Misty, parse_reply, fen
from .engine.rules import Move, Position, adjudicate, legal_moves
from .engine.verification import exhaustive, replay
from .restart_matches import _binding, _family, _write

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/experiments/engine-search/e0.json'
CFG = read(CONFIG)
BASE = ROOT/CFG['out']
SOURCE = ROOT/CFG['source']
STOP = BASE/'STOP'
LIMITS = {'max_nodes': CFG['game_nodes']}
TIERS = [dict(depth=4, movetime=0, nodes=200000), dict(depth=24, movetime=100, nodes=200000)]


def frozen_cases():
    for file, expected in CFG['hashes'].items():
        require(sha256_file(SOURCE/file) == expected, file)
    roster = read(SOURCE/'protocol/roster.json')
    players = {name:roster[name] for name in ('M1','H0')}
    for ref in [*players.values(), CFG['misty']]:
        _binding(ROOT, ref)
    simple = read(_binding(ROOT, CFG['simple']))['cases']
    complex_cases = [json.loads(line) for line in
                     (SOURCE/'training/fitC/tactics/complex.jsonl').read_text().splitlines()]
    require(len(simple)==18 and len(complex_cases)==32, 'tactics inventory')
    tactics = [dict(id=x['root'], position=x['position'], answers=x['oracle']['acceptable']) for x in simple]
    tactics += [dict(id=x['id'], position=x['position'], answers=x['proof']['acceptable']) for x in complex_cases]
    seen = {_family(Position.from_dict(x['position'])) for x in tactics}
    require(len({_family(Position.from_dict(x['position'])) for x in complex_cases})==32, 'tactic families')
    groups = {k:[] for k in ('early','middle','late')}
    entries = [item for part in range(3) for item in
               read(SOURCE/f'evaluation/C/round-00-part-{part}/receipt.json')['games']]
    require(len({item['path'] for item in entries})==1920, 'C13 inventory')
    entries.sort(key=lambda x:hashlib.sha256(x['path'].encode()).digest())
    for item in entries:
        if all(len(v)==CFG['samples'] for v in groups.values()):
            break
        task = item['assignment']
        record = read(_binding(ROOT,item))
        end = record['log']['final']
        if sum(bool(x) for x in end['board'])<=8:
            group='late'
        else:
            group=('early','middle')[(task['opening']+task['swap'])%2]
        if len(groups[group])==CFG['samples']:
            continue
        require(record['assignment']==task and record['status']=='terminal', 'game binding')
        states = replay(record['log'])
        ids = [i for i in range(17,len(states)-1) if states[i]['side']==(1 if not task['swap'] else -1)]
        if group=='late':
            ids.reverse()
        elif group=='middle':
            ids.sort(key=lambda i:abs(i-(len(states)+16)//2))
        for i in ids:
            n = sum(bool(x) for x in states[i]['board'])
            if not {'early':i<=36 and n>=12,'middle':i>36 and n>=9,'late':n<=8}[group]:
                continue
            key = _family(Position.from_dict(states[i]))
            if key not in seen:
                seen.add(key)
                groups[group].append(dict(group=group, id=task['id'], ply=i, position=states[i]))
                break
    require(all(len(v)==CFG['samples'] for v in groups.values()), str({k:len(v) for k,v in groups.items()}))
    groups['danger'] = [dict(group='danger',id=x['id'],position=x['position']) for x in tactics[18:]]
    roots = [x for row in zip(*groups.values()) for x in row]
    require(len({r['id'] for r in roots})==128, 'duplicate roots')
    openings = [x['log'] for x in read(SOURCE/'protocol/C.json')['games'][:4]]
    for op in openings:
        replay(op)
    return dict(players=players, roots=roots, tactics=tactics, openings=openings)


def tasks():
    return ([(kind,i) for kind,n in [('rules',16),('misty',2),('tactic',50),
                                     ('bench',128),('game',8)] for i in range(n)])


def artifact(task):
    return BASE/f'{task[0]}-{task[1]:03}.json'


def immutable(path, data):
    if path.exists():
        require(read(path)==data, 'identity drift '+path.name)
    else:
        _write(path,data)


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def check_native(p,tier,item):
    reply = item['reply']
    parsed = parse_reply(reply['response_lines'],p,tier)
    require('id name MistyJungle 0.0.7' in item['handshake'] and
            all(reply[k]==v for k,v in parsed.items()) and reply['request_fen']==fen(p)
            and not reply['reps_supplied'] and reply['request_go']==
            'go depth {depth} movetime {movetime} nodes {nodes} noise 0 seed 1729'.format(**tier),
            'Misty handshake or decision')


def measure(state,actor,limits,model='M1'):
    if STOP.exists():
        raise InterruptedError
    p=Position.from_dict(state)
    result=decide(p,MODELS[actor][model],limits)
    result.update(actor=actor,model=model)
    return result


def compute(kind,i):
    if kind=='game':
        opening = CASES['openings'][i//2]
        sides = ['reference','candidate'][::(-1 if i%2 else 1)]
        g=Game.replay(opening)
        turns=[]
        while not adjudicate(g.position):
            actor=sides[0 if g.position.side==1 else 1]
            decision=measure(g.position.to_dict(),actor,LIMITS)
            require(decision['result']['completed_depth']>0, 'incomplete self-control')
            g.push(Move(*decision['result']['move']))
            turns.append(decision)
        return dict(sides=sides,log=g.to_dict(),turns=turns)
    if kind=='tactic':
        state=CASES['tactics'][i]['position']
        return [measure(state,'reference',CFG['profiles']['nodes960'],name) for name in ('H0','M1')]
    state=CASES['roots'][i]['position']
    p=Position.from_dict(state)
    if kind=='misty':
        stderr=BASE/f'native-{i}-{time.time_ns()}.log'
        with Misty(_binding(ROOT,CFG['misty']),stderr) as engine:
            data=dict(handshake=engine.handshake,reply=engine.choose(p,TIERS[i]))
        require(not stderr.stat().st_size, 'native stderr')
        return data
    if kind=='rules':
        counts={}
        g=Game(p)
        for move in inspect_state(p):
            g.push(Move(*move))
            counts[str(move)]=paths(g,1)
            g.pop()
            require(g.position==p, 'root undo')
        rows=[]
        for depth in (1,2,3):
            score,best=exhaustive(state,depth,MODELS['reference']['M1'])
            rows.append(dict(score=score,best=sorted(map(list,best)),
                             decision=measure(state,'reference',dict(max_depth=depth))))
        return dict(paths=counts,rows=rows)
    trials=[]
    for rep in range(CFG['repeats']):
        for profile,limits in CFG['profiles'].items():
            actor=('reference','candidate')[(i//4+rep)%2]
            trials.append(dict(profile=profile,rep=rep,**measure(state,actor,limits)))
    return trials

def validate(kind,i,data,deep=False):
    if kind=='game':
        sides=['reference','candidate'][::(-1 if i%2 else 1)]
        require(all(t['model']=='M1' for t in data['turns']), 'game model')
        return verify_game(data,CASES['openings'][i//2],sides,LIMITS,PORTABLE['M1'])
    if kind=='tactic':
        case=CASES['tactics'][i]
        require([x['model'] for x in data]==['H0','M1'], 'tactical pair')
        return {x['model']:int(audit(case['position'],x,CFG['profiles']['nodes960'],
                                     PORTABLE[x['model']])['move'] in case['answers']) for x in data}
    state=CASES['roots'][i]['position']
    p=Position.from_dict(state)
    if kind=='misty':
        check_native(p,TIERS[i],data)
        return data['reply']['completed_depth']
    if kind=='rules':
        require(len(data['rows'])==3 and len(data['paths'])==len(inspect_state(p)), 'proof inventory')
        for depth,row in enumerate(data['rows'],1):
            if deep:
                value,best=exhaustive(state,depth,MODELS['reference']['M1'])
                require(value==row['score'] and sorted(map(list,best))==row['best'], 'oracle drift')
            r=audit(state,row['decision'],dict(max_depth=depth),PORTABLE['M1'])
            require(abs(r['value']-row['score'])<=1e-12 and r['move'] in row['best'], 'minimax mismatch')
        if deep:
            require(paths(Game(p),2)==sum(data['paths'].values()), 'path count')
        return sum(data['paths'].values())
    require([(x['rep'],x['profile']) for x in data]==
            [(rep,k) for rep in range(CFG['repeats']) for k in CFG['profiles']], 'schedule mismatch')
    fixed={}
    for x in data:
        profile=x['profile']
        require(x['actor']==('reference','candidate')[(i//4+x['rep'])%2] and x['model']=='M1','entry')
        limits=CFG['profiles'][profile]
        r=audit(state,x,limits,PORTABLE['M1'])
        if 'time_limit' not in limits:
            sig=signature(r)
            require(sig==fixed.setdefault(profile,sig),'fixed repeat drift')
    return [(x['profile'],x['elapsed'],x['result']['completed_depth'],x['result']['nodes']) for x in data]


def worker(task,verify):
    kind,i=task
    path=artifact(task)
    try:
        if STOP.exists() and not verify:
            return None
        if path.exists():
            obj=read(path)
            require(obj['key']==[kind,i] and obj['run']==RUN and digest(obj['data'])==obj['check'],
                    'artifact identity or hash '+str(path))
            return validate(kind,i,obj['data'],verify)
        require(not verify, 'missing '+str(path))
        data=compute(kind,i)
        result=validate(kind,i,data)
        _write(path,dict(key=[kind,i],run=RUN,check=digest(data),data=data))
        return result
    except InterruptedError:
        if not STOP.exists():
            raise
        return None
    except Exception as exc:
        _write(BASE/f'failure-{kind}-{i}-{time.time_ns()}.json',dict(error=repr(exc),task=task))
        if not verify:
            STOP.touch()
        raise


def summarize(results):
    scores=[results['game',i] for i in range(8)]
    for i in range(0,8,2):
        require(sum(scores[i:i+2])==1, 'colour control')
        games=[read(artifact(('game',j)))['data']['log'] for j in (i,i+1)]
        require(games[0]==games[1],'control trajectories differ')
    tactical={name:[sum(results['tactic',i][name] for i in rg) for rg in (range(18),range(18,50))]
              for name in ('H0','M1')}
    require(all(x[0]==18 and x[1]>=31 for x in tactical.values()), 'tactic regression')
    stats={}
    for profile in CFG['profiles']:
        sample=[(t,depth,nodes) for i in range(128) for k,t,depth,nodes in results['bench',i] if k==profile]
        times=sorted(1000*t for t,_,_ in sample)
        stats[profile]=dict(count=len(times),median_ms=median(times),p95_ms=times[int(.95*len(times))],
                            mean_depth=mean(x[1] for x in sample),nps=sum(x[2] for x in sample)/sum(times)*1000)
    return dict(run=RUN,stats=stats,game_scores=scores,tactics=tactical,oracle_roots=16,
                misty_depths=[results['misty',i] for i in range(2)],verified_tasks=len(results))


def init_worker(queue):
    cpu=queue.get()
    os.sched_setaffinity(0,{cpu})
    decide(Position.from_dict(CASES['roots'][0]['position']),MODELS['reference']['M1'],LIMITS)


def batch(lease=None):
    verify=lease is None
    todo=tasks()
    require(len(todo)==len(set(todo)), 'duplicate assignment')
    results={}
    ctx=mp.get_context('fork')
    cpus=ctx.Queue()
    for cpu in CFG['cores']:
        cpus.put(cpu)
    with ProcessPoolExecutor(max_workers=len(CFG['cores']),mp_context=ctx,
                             initializer=init_worker,initargs=(cpus,)) as pool:
        for subset in (todo[:18],todo[18:68],todo[68:84],todo[84:196],todo[196:]):
            pending={pool.submit(worker,t,verify):t for t in subset}
            while pending:
                done,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                for future in done:
                    key=pending.pop(future)
                    results[key]=future.result()
                if lease and lease.pulse(stage=subset[0][0],finished=len(results),total=len(todo)):
                    for f in pending:
                        f.cancel()
                    for f in pending:
                        if not f.cancelled():
                            f.result()
                    return
            print('verified',len(results),'of',len(todo),flush=True)
    data=summarize(results)
    if verify:
        require(read(BASE/'summary.json')==data,'summary mismatch')
        print('independent verification passed',data)
    else:
        immutable(BASE/'summary.json',data)
        lease.pulse(stage='complete')


def main():
    global CASES, MODELS, PORTABLE, RUN
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['run','verify','pause','status'])
    action=parser.parse_args().action
    if action in ('pause','status'):
        if action=='pause':
            STOP.touch()
        if (BASE/'status.json').exists():
            s=read(BASE/'status.json')
            print(s['state'],s['progress'],'attempt',s['attempt'],'heartbeat',time.ctime(s['heartbeat']))
        else:
            print('not started')
        return
    require(__debug__ and committed_config(ROOT,CONFIG)==CFG,'unsafe runtime')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    identity=dict(revision=revision,config=sha256_file(CONFIG),python=sys.version,system=platform.platform())
    CASES=frozen_cases()
    RUN=digest([identity,digest(CASES)])
    fast,PORTABLE=evaluators(ROOT,CASES['players'])
    MODELS={'reference':fast,'candidate':fast}
    if action=='verify':
        require(read(BASE/'cases.json')==CASES and read(BASE/'status.json')['state']=='completed','not final')
        batch()
        return
    with Session(BASE,dict(**identity,run=RUN),CFG['seconds']) as lease:
        immutable(BASE/'cases.json',CASES)
        batch(lease)


if __name__=='__main__':
    main()
