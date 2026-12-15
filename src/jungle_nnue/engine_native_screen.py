"""E1b fresh-opening replication with fixed CPU lanes; original runs stay frozen."""
import fcntl
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

from .c12_session import Session
from .engine.cpu_lanes import run_lanes, verify_intervals
from .engine.game import Game
from .engine.rules import Move, Position, adjudicate
from .engine.verification import replay
from .engine.native_transport import request, SCHEMA
from .engine_native_matches import validate, native_identity, check_protocol as check_old_protocol
from .engine_native_trial import ROOT, read, write, digest, check_manifest, load_models, timed
from .restart_matches import _family, make_openings

CONFIG = ROOT/'configs/experiments/engine-search/e1b-screen-v2.json'
CFG = read(CONFIG)
BASE, SOURCE = ROOT/CFG['out'], ROOT/CFG['source']


def bound(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=digest(path.read_bytes()))


def check_record(item, identity):
    original = dict(item)
    del original['identity']; del original['check']
    if item['identity'] != identity or item['check'] != digest(json.dumps(original, sort_keys=True).encode()):
        raise ValueError('screen game checksum or identity differs')


def prior_used():
    return sum(read(SOURCE/name)['used'] for name in ('status.json', 'screen/status.json',
                                                    'screen/preparation/status.json'))


def prepare(lease):
    if (BASE/'protocol.json').exists():
        return read(BASE/'protocol.json')
    if not read(SOURCE/'summary.json')['stats']['speed_screen'] or read(SOURCE/'screen/summary.json')['valid_games'] != 32:
        raise ValueError('parent performance or diagnostic screen incomplete')
    check_old_protocol()
    backend = check_manifest(SOURCE/'protocol/manifest.json')
    blocked = set(read(SOURCE/'screen/blocked.json'))
    old_identity = digest((SOURCE/'screen/protocol.json').read_bytes())
    sources = [bound(SOURCE/'screen/protocol.json'), bound(SOURCE/'screen/blocked.json')]
    for path in sorted((SOURCE/'screen').glob('game-*.json')):
        item = read(path); check_record(item, old_identity); sources.append(bound(path))
        blocked.update(_family(Position.from_dict(s)) for s in replay(item['log'])[9:])
        if lease.pulse(stage='exclude_old_screen', games=len(sources)-2):
            return None
    for opening in read(SOURCE/'screen/openings.json')['games']:
        blocked.update(_family(Position.from_dict(s)) for s in replay(opening['log'])[9:])
    topology = {}
    for cpu in CFG['cores']:
        folder = Path('/sys/devices/system/cpu')/f'cpu{cpu}/topology'
        topology[str(cpu)] = [(folder/'physical_package_id').read_text().strip(),
                              (folder/'core_id').read_text().strip()]
    if len({tuple(v) for v in topology.values()}) != len(CFG['cores']):
        raise ValueError('screen CPUs share a physical core')
    openings = make_openings(dict(opening_seed=CFG['opening_seed'], opening_count=24, opening_plies=16), blocked)
    write(BASE/'openings.json', openings); write(BASE/'blocked.json', sorted(blocked))
    protocol = dict(version=CFG['version'], experiment_date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),
        revision=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(), config=bound(CONFIG),
        backend=bound(SOURCE/'protocol/manifest.json'), openings=bound(BASE/'openings.json'),
        blocked=bound(BASE/'blocked.json'), source=sources, topology=topology,
        code=[bound(Path(__file__)), bound(ROOT/'src/jungle_nnue/engine/cpu_lanes.py')],
        parent_used=prior_used(), native_identity=native_identity(backend))
    write(BASE/'protocol.json', protocol)
    return protocol


def check_protocol():
    protocol = read(BASE/'protocol.json')
    for ref in [protocol[k] for k in ('config','backend','openings','blocked')]+protocol['code']+protocol['source']:
        if digest((ROOT/ref['path']).read_bytes()) != ref['sha256']:
            raise ValueError('replication protocol changed: '+ref['path'])
    return protocol


def worker():
    message = json.loads(sys.stdin.read(1024*1024+1))
    if (set(message) != {'id','cpu','identity'} or type(message['cpu']) is not int
            or type(message['id']) is not int or message['cpu'] not in CFG['cores'] or not 0 <= message['id'] < 48):
        raise ValueError('invalid screen worker request')
    if digest((BASE/'protocol.json').read_bytes()) != message['identity']:
        raise ValueError('screen worker identity differs')
    protocol = check_protocol(); cpu = message['cpu']
    os.sched_setaffinity(0, {cpu})
    with (BASE/f'cpu-{cpu}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models, _, _ = load_models(check_manifest(SOURCE/'protocol/manifest.json'))
        index = message['id']; opening = read(BASE/'openings.json')['games'][index//2]
        game = Game.replay(opening['log']); sides = ['native','lookup'][::(-1 if index%2 else 1)]; turns=[]
        while adjudicate(game.position) is None:
            actor = sides[0 if game.position.side==1 else 1]
            decision = timed(game.position,models[actor]['M1'],{'time_limit':CFG['time_limit']})
            if decision['result']['completed_depth'] < 1:
                raise ValueError('zero completed iteration')
            game.push(Move(*decision['result']['move'])); turns.append(dict(actor=actor,**decision))
        winner = game.to_dict()['result']['winner']
        item = dict(id=index,opening_family=index//2,opening_seed=opening['seed'],sides=sides,
                    log=game.to_dict(),turns=turns,native_identity=models['native']['M1'].identity,
                    affinity=sorted(os.sched_getaffinity(0)),
                    score_native=.5 if not winner else float(sides[0 if winner==1 else 1]=='native'))
        print(json.dumps(dict(schema=SCHEMA,identity=message['identity'],data=item),allow_nan=False))


def summarize(records, accepted, rejected, identity):
    values=np.array([sum(r['score_native'] for r in records if r['opening_family']==f)/2 for f in accepted])
    rng=np.random.default_rng(CFG['statistics_seed'])
    means=values[rng.integers(len(values),size=(20000,len(values)))].mean(axis=1)
    return dict(identity=identity,valid_games=len(records),accepted=accepted,rejected=rejected,
                score=float(values.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),
                wins=sum(r['score_native']==1 for r in records),draws=sum(r['score_native']==.5 for r in records),
                losses=sum(r['score_native']==0 for r in records),
                by_colour={c:float(np.mean([r['score_native'] for r in records
                    if r['sides'][0 if c=='black' else 1]=='native'])) for c in ('black','white')},
                mean_depth={a:float(np.mean([d['result']['completed_depth'] for r in records for d in r['turns']
                                             if d['actor']==a])) for a in ('native','lookup')},
                mean_seconds={a:float(np.mean([d['elapsed'] for r in records for d in r['turns']
                                               if d['actor']==a])) for a in ('native','lookup')},
                terminal_reasons={k:sum(r['log']['result']['reason']==k for r in records)
                                  for k in sorted({r['log']['result']['reason'] for r in records})})


def run():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT).strip():
        raise ValueError('replication requires a clean worktree')
    BASE.mkdir(parents=True,exist_ok=True); os.sched_setaffinity(0,{CFG['host_cpu']})
    if (BASE/'summary.json').exists():
        check_protocol();print('replication completed; use verify',flush=True);return
    initial_identity=digest(CONFIG.read_bytes()+Path(__file__).read_bytes()+(SOURCE/'protocol/manifest.json').read_bytes())
    with Session(BASE,initial_identity,CFG['seconds_total']-prior_used()) as lease:
        protocol=prepare(lease)
        if protocol is None:return
        check_protocol(); identity=digest((BASE/'protocol.json').read_bytes())
        _, portable, _=load_models(check_manifest(SOURCE/'protocol/manifest.json'))
        openings=read(BASE/'openings.json')['games']; blocked=set(read(BASE/'blocked.json')); accepted=[];rejected=[]
        for families in (range(4),range(4,16),*[(f,) for f in range(16,24)]):
            if len(accepted)==16:break
            tasks=[2*f+swap for f in families for swap in (0,1) if not (BASE/f'game-{2*f+swap:03}.json').exists()]
            cancel=lambda:lease.stop.exists() or lease.remaining()<=CFG['reserve']

            def job(task,cpu,stop):
                item=request([sys.executable,'-B','-m','jungle_nnue.engine_native_screen','worker'],
                               dict(id=task,cpu=cpu,identity=identity),identity,CFG['worker_timeout'],stop)
                if item['id'] != task:raise ValueError('worker returned a different game ID')
                return item

            def save(item,interval):
                if item['native_identity']!=protocol['native_identity'] or item['affinity']!=[interval['cpu']]:
                    raise ValueError('native or CPU identity differs')
                score,overlap=validate(item,openings[item['id']//2],portable['M1'],blocked)
                item.update(lane=interval,overlap=overlap)
                write(BASE/f"game-{item['id']:03}.json",dict(identity=identity,
                      check=digest(json.dumps(item,sort_keys=True).encode()),**item))
                lease.pulse(stage='games',completed=len(list(BASE.glob('game-*.json'))))

            try:run_lanes(tasks,CFG['cores'],job,save,cancel)
            except InterruptedError:
                lease.stop.touch();return
            except BaseException as error:
                lease.stop.touch();write(BASE/'failure.json',dict(error=repr(error)));raise
            for family in families:
                pair=[read(BASE/f'game-{2*family+swap:03}.json') for swap in (0,1)]
                for item in pair:check_record(item,identity)
                (rejected if any(r['overlap'] for r in pair) else accepted).append(family)
            print('verified screen families',len(accepted),'rejected',rejected,flush=True)
        if len(accepted)!=16:raise ValueError('insufficient reserve openings')
        records=[read(BASE/f'game-{2*f+swap:03}.json') for f in accepted for swap in (0,1)]
        verify_intervals(records)
        result=summarize(records,accepted,rejected,identity);write(BASE/'summary.json',result)
        lease.pulse(stage='completed',valid_games=32);print(json.dumps(result),flush=True)


def verify():
    protocol=check_protocol(); identity=digest((BASE/'protocol.json').read_bytes())
    _,portable,_=load_models(check_manifest(SOURCE/'protocol/manifest.json'))
    result=read(BASE/'summary.json'); openings=read(BASE/'openings.json')['games'];blocked=set(read(BASE/'blocked.json'))
    records=[];interval_records=[]
    for family in result['accepted']+result['rejected']:
        overlaps=[]
        for swap in (0,1):
            item=read(BASE/f'game-{2*family+swap:03}.json');check_record(item,identity)
            if item['native_identity']!=protocol['native_identity'] or item['affinity']!=[item['lane']['cpu']]:
                raise ValueError('saved native or CPU identity differs')
            score,overlap=validate(item,openings[family],portable['M1'],blocked)
            if overlap!=item['overlap']:raise ValueError('overlap differs')
            overlaps.append(overlap);interval_records.append(item)
            if family in result['accepted']:records.append(item)
        if any(overlaps)!=(family in result['rejected']):raise ValueError('family inclusion differs')
    verify_intervals(interval_records)
    if result!=summarize(records,result['accepted'],result['rejected'],identity):raise ValueError('summary differs')
    print('verified 32 fresh games and all CPU lane intervals')


if __name__=='__main__':
    action=sys.argv[1]
    if action=='worker':worker()
    elif action=='run':run()
    elif action=='verify':verify()
    elif action=='pause':BASE.mkdir(parents=True,exist_ok=True);(BASE/'STOP').touch()
    elif action=='status':
        if (BASE/'status.json').exists():
            s=read(BASE/'status.json');print(s['state'],s['progress'],'used',round(s['used']))
    else:raise SystemExit('run | verify | pause | status | worker')
