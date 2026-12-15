"""E1b same-weight 350ms development games, isolated from historical matches."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import subprocess
from pathlib import Path
import sys
import time

import numpy as np

from .c12_session import Session
from .engine.benchmark import audit, require
from .engine.game import Game
from .engine.rules import Move, Position, adjudicate
from .engine.verification import replay
from .engine.native_transport import SCHEMA, request
from .restart_matches import _family, make_openings
from .engine_native_trial import ROOT, cfg, output, read, write, digest, check_manifest, load_models, timed


def base():
    return output()/'screen'


def bound(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path.read_bytes()))


def prepare(lease=None):
    destination=base()
    if (destination/'protocol.json').exists():return read(destination/'protocol.json')
    started=time.perf_counter()
    write(destination/'progress.json',dict(stage='preparing',historical_games=0))
    require(read(output()/'summary.json')['stats']['speed_screen'],'native speed screen failed')
    ab=ROOT/'artifacts/runs/rl-c13/20261215-v1'
    ref=read(ab/'openings.done.json')['blocked'];p=ROOT/ref['path']
    require(digest(p.read_bytes())==ref['sha256'],'old exclusions changed')
    blocked=set(read(p));sources=[ref];games=0
    for run,stages in [('20261215-v1',('A','B','probe')),('20261215-c',('C',))]:
        folder=ROOT/'artifacts/runs/rl-c13'/run
        for stage in stages:
            path=folder/'evaluation'/stage/'games.csv';sources.append(bound(path))
            with path.open() as stream:
                for item in csv.DictReader(stream):
                    if (destination/'STOP').exists() or (lease is not None and
                            (lease.stop.exists() or lease.remaining()<=60)):
                        raise InterruptedError('screen preparation paused')
                    raw=(ROOT/item['trace_path']).read_bytes()
                    require(digest(raw)==item['trace_sha256'],'historical trace changed')
                    states=replay(json.loads(raw)['log'])
                    blocked.update(_family(Position.from_dict(s)) for s in states[9:]);games+=1
                    if lease is not None and games%100==0:lease.pulse(stage='history',games=games)
                    if games%1000==0:
                        print('excluded historical games',games,flush=True)
                        write(destination/'progress.json',dict(stage='preparing',historical_games=games))
    old=ROOT/'artifacts/runs/engine-search/e0-v1'
    for i in range(8):
        p=old/f'game-{i:03}.json';sources.append(bound(p))
        blocked.update(_family(Position.from_dict(s)) for s in replay(read(p)['data']['log'])[9:])
    cases=read(old/'cases.json')
    blocked.update(_family(Position.from_dict(row['position'])) for row in cases['roots']+cases['tactics'])
    opens=make_openings(dict(opening_seed=cfg()['screen_opening_seed'],opening_count=40,opening_plies=16),blocked)
    destination.mkdir(parents=True,exist_ok=True)
    write(destination/'openings.json',opens)
    write(destination/'blocked.json',sorted(blocked))
    manifest=dict(backend=bound(output()/'protocol/manifest.json'),code=bound(Path(__file__)),
                  openings=bound(destination/'openings.json'),blocked=bound(destination/'blocked.json'),
                  source=sources,historical_games=games,prepare_seconds=(lease.limit-lease.remaining()
                    if lease is not None else time.perf_counter()-started),
                  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write(destination/'protocol.json',manifest)
    return manifest


def native_identity(manifest):
    return dict(abi='jungle-terra-native-f64-v1',source_sha256=manifest['models']['M1']['source']['sha256'],
                artifact_sha256=manifest['models']['M1']['sha256'],library_sha256=manifest['build']['library_sha256'])


def check_protocol():
    manifest=read(base()/'protocol.json')
    for key in ('backend','code','openings','blocked'):
        ref=manifest[key];require(digest((ROOT/ref['path']).read_bytes())==ref['sha256'],'screen identity changed')
    for ref in manifest['source']:
        require(digest((ROOT/ref['path']).read_bytes())==ref['sha256'],'historical inventory changed')
    return manifest


def validate(item,opening,portable,blocked):
    states=replay(item['log']);offset=len(opening['log']['moves'])
    require(item['log']['initial']==opening['log']['initial'] and
            item['log']['moves'][:offset]==opening['log']['moves'],'wrong opening')
    require(item['log']['result'] is not None and len(item['turns'])==len(states)-1-offset,'partial game')
    sides=['native','lookup'][::(-1 if item['id']%2 else 1)]
    require(item['sides']==sides,'wrong sides')
    limits={'time_limit':cfg()['screen_seconds']}
    for i,decision in enumerate(item['turns'],offset):
        require(decision['actor']==sides[0 if states[i]['side']==1 else 1],'wrong actor')
        result=audit(states[i],decision,limits,portable)
        require(result['move']==item['log']['moves'][i]['move'],'wrong played move')
    winner=item['log']['result']['winner']
    score=.5 if not winner else float(sides[0 if winner==1 else 1]=='native')
    require(item['score_native']==score,'wrong score')
    overlap=any(_family(Position.from_dict(s)) in blocked for s in states[9:])
    return score,overlap


def worker():
    message=json.loads(sys.stdin.read(1024*1024+1))
    require(set(message)=={'identity','id','cpu'} and type(message['id']) is int and 0<=message['id']<80,
            'bad game request')
    require(message['cpu'] in cfg()['cores'],'bad core')
    require(digest((base()/'protocol.json').read_bytes())==message['identity'],'bad game identity')
    os.sched_setaffinity(0,{message['cpu']});check_protocol()
    manifest=check_manifest(output()/'protocol/manifest.json');models,portable,_=load_models(manifest)
    i=message['id'];opening=read(base()/'openings.json')['games'][i//2]
    game=Game.replay(opening['log']);sides=['native','lookup'][::(-1 if i%2 else 1)];turns=[]
    while adjudicate(game.position) is None:
        actor=sides[0 if game.position.side==1 else 1]
        decision=timed(game.position,models[actor]['M1'],{'time_limit':cfg()['screen_seconds']})
        require(decision['result']['completed_depth']>0,'zero completed iteration')
        game.push(Move(*decision['result']['move']));turns.append(dict(actor=actor,**decision))
    winner=game.to_dict()['result']['winner']
    item=dict(id=i,opening_family=i//2,opening_seed=opening['seed'],sides=sides,log=game.to_dict(),turns=turns,
              native_identity=models['native']['M1'].identity,
              score_native=.5 if not winner else float(sides[0 if winner==1 else 1]=='native'))
    blocked=set(read(base()/'blocked.json'))
    score,overlap=validate(item,opening,portable['M1'],blocked)
    item['overlap']=overlap
    print(json.dumps(dict(schema=SCHEMA,identity=message['identity'],data=item),allow_nan=False))


def run():
    destination=base();destination.mkdir(parents=True,exist_ok=True)
    (destination/'STOP').unlink(missing_ok=True)
    os.sched_setaffinity(0,{cfg()['host_cpu']})
    if not (destination/'protocol.json').exists():
        identity=digest((output()/'protocol/manifest.json').read_bytes()+Path(__file__).read_bytes())
        with Session(destination/'preparation',identity,cfg()['seconds']-read(output()/'status.json')['used']) as lease:
            try:protocol=prepare(lease)
            except InterruptedError:
                lease.stop.touch();write(destination/'progress.json',dict(stage='paused'));return
    else:protocol=prepare()
    check_protocol();identity=digest((destination/'protocol.json').read_bytes())
    manifest=check_manifest(output()/'protocol/manifest.json');_,portable,_=load_models(manifest)
    opens=read(destination/'openings.json')['games'];blocked=set(read(destination/'blocked.json'))
    remaining=cfg()['seconds']-read(output()/'status.json')['used']-protocol['prepare_seconds']
    os.sched_setaffinity(0,{cfg()['host_cpu']})
    if (destination/'summary.json').exists():
        print('screen already completed; use verify',flush=True);return
    with Session(destination,identity,remaining) as lease:
        accepted=[];rejected=[]
        # First four families are the 8-game wiring/cost pilot; their results are retained.
        for families in (range(4),range(4,16),*[(i,) for i in range(16,40)]):
            if len(accepted)==16:break
            ids=[2*i+swap for i in families for swap in (0,1) if not (destination/f'game-{2*i+swap:03}.json').exists()]
            with ThreadPoolExecutor(max_workers=8) as pool:
                cancel=lambda:lease.stop.exists() or lease.remaining()<=60
                jobs={pool.submit(request,[sys.executable,'-B','-m','jungle_nnue.engine_native_matches','worker'],
                                  dict(identity=identity,id=i,cpu=cfg()['cores'][j%8]),identity,
                                  cfg()['worker_timeout'],cancel):i for j,i in enumerate(ids)}
                for future in as_completed(jobs):
                    try:item=future.result()
                    except InterruptedError:
                        lease.stop.touch();return
                    except BaseException as error:
                        lease.stop.touch();write(destination/'failure.json',dict(game=jobs[future],error=repr(error)));raise
                    require(item['id']==jobs[future],'game ID differs')
                    require(item['native_identity']==native_identity(manifest),'native game identity differs')
                    validate(item,opens[item['id']//2],portable['M1'],blocked)
                    write(destination/f"game-{item['id']:03}.json",dict(identity=identity,
                          check=digest(json.dumps(item,sort_keys=True,allow_nan=False).encode()),**item))
                    lease.pulse(stage='games',completed=len(list(destination.glob('game-*.json'))))
            for family in families:
                pair=[read(destination/f'game-{2*family+swap:03}.json') for swap in (0,1)]
                for item in pair:
                    check=dict(item);del check['identity'];del check['check']
                    require(item['identity']==identity and item['check']==digest(json.dumps(check,sort_keys=True,allow_nan=False).encode()),
                            'saved game checksum')
                if any(x['overlap'] for x in pair):rejected.append(family)
                else:accepted.append(family)
            print('screen families',len(accepted),'rejected',rejected,flush=True)
            require(lease.remaining()>60,'screen budget insufficient')
        require(len(accepted)==16,'reserve openings insufficient')
        records=[read(destination/f'game-{2*family+swap:03}.json') for family in accepted for swap in (0,1)]
        values=np.array([mean_pair(records, family) for family in accepted])
        rng=np.random.default_rng(73701);means=values[rng.integers(16,size=(20000,16))].mean(axis=1)
        result=dict(identity=identity,valid_games=32,accepted=accepted,rejected=rejected,
                    wins=sum(x['score_native']==1 for x in records),draws=sum(x['score_native']==.5 for x in records),
                    losses=sum(x['score_native']==0 for x in records),score=float(values.mean()),
                    ci95=np.quantile(means,[.025,.975]).tolist(),
                    mean_depth={a:float(np.mean([d['result']['completed_depth'] for x in records for d in x['turns'] if d['actor']==a]))
                                for a in ('native','lookup')},
                    mean_seconds={a:float(np.mean([d['elapsed'] for x in records for d in x['turns'] if d['actor']==a]))
                                  for a in ('native','lookup')},
                    by_colour={colour:float(np.mean([x['score_native'] for x in records
                        if x['sides'][0 if colour=='black' else 1]=='native'])) for colour in ('black','white')},
                    terminal_reasons={reason:sum(x['log']['result']['reason']==reason for x in records)
                        for reason in sorted({x['log']['result']['reason'] for x in records})})
        write(destination/'summary.json',result);lease.pulse(stage='completed',valid_games=32)
        write(destination/'progress.json',dict(stage='completed',valid_games=32))
        print(json.dumps(result),flush=True)


def mean_pair(records,family):
    return sum(x['score_native'] for x in records if x['opening_family']==family)/2


def verify():
    check_protocol();manifest=check_manifest(output()/'protocol/manifest.json');_,portable,_=load_models(manifest)
    result=read(base()/'summary.json');opens=read(base()/'openings.json')['games'];blocked=set(read(base()/'blocked.json'))
    records=[]
    for family in result['accepted']+result['rejected']:
        overlaps=[]
        for swap in (0,1):
            item=read(base()/f'game-{2*family+swap:03}.json')
            require(item['identity']==result['identity'],'game identity')
            check=dict(item);del check['identity'];del check['check']
            require(item['check']==digest(json.dumps(check,sort_keys=True,allow_nan=False).encode()),'game checksum')
            require(item['native_identity']==native_identity(manifest),'native game identity')
            score,overlap=validate(item,opens[family],portable['M1'],blocked)
            require(item['overlap']==overlap,'overlap differs');overlaps.append(overlap)
            if family in result['accepted']:records.append(item)
        require(any(overlaps)==(family in result['rejected']),'wrong family inclusion')
    require(len(records)==32 and sum(x['score_native'] for x in records)/32==result['score'],'score differs')
    print('verified 32 E1b same-weight development games')


if __name__=='__main__':
    action=sys.argv[1]
    if action=='worker':worker()
    elif action=='run':run()
    elif action=='verify':verify()
    else:raise SystemExit('run | verify | worker')
