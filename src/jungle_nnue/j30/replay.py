"""End-to-end throughput on fixed historical games. No new training samples."""
import argparse
from contextlib import nullcontext
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time
import json

from jungle_nnue.engine.native_misty import Misty
from jungle_nnue.engine.rules import Move, initial_position, play, adjudicate
from .benchmark import (ROOT, OLD, NIGHT, LABELS, WIDTHS, BUDGETS, configure, engine,
                        digest, require, read, save, ref_game, signatures, signature)


def select():
    ledger = read(OLD/'admission.json')['ledger'][:24]
    train = [dict(group='G1', family=r['family'], key=k, sha=h, admitted=r['accepted'])
             for r in ledger for k,h in zip(r['keys'],r['hashes'])]
    matches = [json.loads(x) for x in (NIGHT/'review/matches/external.jsonl').read_text().splitlines()]
    selected = sorted({m['family'] for m in matches})[:2]
    external = [dict(group='E',family=r['family'],key=r['key'],sha=r['sha'],admitted=True)
                for r in matches if r['pair']=='E-Misty' and r['family'] in selected]
    require(len(train)==48 and len(external)==8, 'sample count')
    return dict(G1=train, E=external)


def init(plan, mode, out, group, barrier, workers):
    global PLAN, MODE, OUT, MODELS
    PLAN, MODE, OUT, MODELS = plan, mode, out, {}
    lane = (mp.current_process()._identity[-1]-1) % workers
    os.sched_setaffinity(0,{plan['cpus'][lane]})
    for seed in (2521,2522):
        e = engine(plan, f'{group}-{seed}',mode)
        e.search(initial_position(),max_nodes=512)
        MODELS[seed] = e
    barrier.wait(120)


def run_game(job):
    t0 = time.perf_counter()
    train = job['group']=='G1'
    ref = ref_game(OLD/'raw/train' if train else NIGHT/'raw/external',job['key'],job['sha'])
    require(job['family']==ref['family'] and ref['nodes']==(8192 if train else 21194), 'source mismatch')
    require(ref['pair']==('G1-G1' if train else 'E-Misty') and not ref.get('reject'), 'unexpected game')
    cfg = PLAN['misty']
    eng = MODELS[ref['seed']]
    p = initial_position()
    for m in ref['prefix']:
        p = play(p,Move(*m))
    turns = []
    tmp = OUT/f"{job['key']}-{time.time_ns()}.err"
    with (nullcontext() if train else Misty(ROOT/cfg['path'],tmp)) as opp:
        for i,old in enumerate(ref['turns']):
            if not train and p.side!=ref['side']:
                r = opp.choose(p,cfg['limits'])
                keys = ('move','score_cp','completed_depth','nodes','request_fen','request_go')
                r['actor']='Misty'
            else:
                d = eng.search(p,max_nodes=ref['nodes']).to_dict()
                r = dict(move=d['move'],depth=d['completed_depth'],v=d['value'],pv=d['pv'],
                         nodes=d['nodes'],evals=d['evaluations'],den=d['extension_triggers'],
                         reason=d['stop_reason'],seconds=d['seconds'],signature=signature(d),
                         actor=f"{job['group']}-{ref['seed']}")
                keys = ('move','depth','v','pv','nodes','evals','den','reason')
            require(all(r[k]==old[k] for k in keys) and r['move']==ref['moves'][i+16],
                    (job['key'],i+17,MODE,[(k,r[k],old[k]) for k in keys if r[k]!=old[k]]))
            turns.append(r)
            p = play(p,Move(*r['move']))
    require(p.ply==len(ref['moves']) and adjudicate(p).to_dict()==ref['end'],'terminal')
    record = dict(**job, seed=ref['seed'], side=ref['side'], result=ref['result'], end=ref['end'],
                  prefix=ref['prefix'], mode=MODE, turns=turns)
    f = OUT/(job['key']+'.json.gz')
    save(f,record)
    require(read(f)==record,'record roundtrip')
    return dict(**job,seed=ref['seed'],side=ref['side'],plies=p.ply,mode=MODE,
                searched=len(turns),seconds=time.perf_counter()-t0,sha256=digest(f.read_bytes()),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(folder):
    plan = configure(folder)
    require(len(read(folder/'numeric.json'))==len(LABELS),'numerics required')
    for n in BUDGETS:
        for label in LABELS:
            paths = [signatures(read(folder/f'w{w}-{label}-{n}.json.gz')) for w in WIDTHS]
            require(all(x==paths[0] for x in paths),'signature gate')
    binary = plan['misty']
    require(digest((ROOT/binary['path']).read_bytes())==binary['sha256'],'Misty digest')
    jobs = select()
    spec = folder/'replay-plan.json'
    if spec.exists():
        require(read(spec)==jobs,'replay sample changed')
    else:
        save(spec,jobs)
    ctx = mp.get_context('spawn')
    for group,w,order in [('G1',12,'AB'),('E',8,'BA')]:
        for mode in order:
            out=folder/f'replay-{group}-{mode}'
            out.mkdir(exist_ok=True)
            filename=out/'batch.json'
            if filename.exists():
                continue
            # All engines and workers ready before measuring steady-state games.
            barrier = ctx.Barrier(w+1)
            with ctx.Pool(w,initializer=init,initargs=(plan,mode,out,group,barrier,w)) as pool:
                barrier.wait(120)
                start=time.perf_counter()
                results=pool.map(run_game,jobs[group],chunksize=1)
                wall=time.perf_counter()-start
            batch=dict(group=group,mode=mode,workers=w,seconds=wall,records=results,
                       completed=len(results),admitted=sum(x['admitted'] for x in results),
                       searched=sum(x['searched'] for x in results))
            save(filename,batch)
            print(time.strftime('%T'),group,mode,wall,batch['admitted']*3600/wall,flush=True)
        for job in jobs[group]:
            a,b=[read(folder/f'replay-{group}-{m}'/(job['key']+'.json.gz')) for m in 'AB']
            require([t.get('signature') for t in a['turns']]==[t.get('signature') for t in b['turns']],
                    'replay signature mismatch')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    run(parser.parse_args().folder.resolve())
