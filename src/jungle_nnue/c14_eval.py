"""C14 fixed-budget candidate screen, independent of sampling games."""
from concurrent.futures import wait, FIRST_COMPLETED
from contextlib import nullcontext
import multiprocessing as mp
import os
import subprocess
import sys
import time
import numpy as np

from .engine_v2_field import pool
from .engine_v2_screen import (ROOT, RUNS, TRIAL, BINARY, read, require, fingerprint, Game,
    Move, Position, adjudicate, replay, Misty, fen, parse_reply, make_openings, _family,
    _write, _binding, Session)
from .data.development import sha256_file

CFG = read(ROOT/'configs/experiments/rl-c14/eval.json')
BASE = ROOT/CFG['output']
FIT = BASE.parent/'fit-v1'
PAIRS = [('8192','768')]+[(arm,opponent) for arm in ('768','3072','8192','old')
                          for opponent in ('M1','H0','D4')]
WIDTH = 2*len(PAIRS)
LIMIT = dict(max_nodes=CFG['nodes'])
D4 = dict(depth=4,movetime=0,nodes=200000)


def setup():
    global native, searchers, portable, binary
    native = read(RUNS/'simd-v2/protocol.json')
    require(read(FIT/'status.json')['state']=='completed','training incomplete')
    for name,item in read(FIT/'models.json').items():
        require(name in ('768','3072','8192','old') and item==read(FIT/name/'result.json'),'arm')
        native['models'][name] = {k:item[k] for k in ('source','artifact')}
        native['unsafe_columns'][name] = item['unsafe']
    require(len(native['models'])==6,'roster')
    for item in native['models'].values():
        for key in ('source','artifact'):
            _binding(ROOT,item[key])
    for key in ('library','baseline_library'):
        _binding(ROOT,native[key])
    binary = _binding(ROOT,BINARY)
    _,searchers,portable,_ = TRIAL.load(native)
    require(all(s.identity['simd_backend']=='avx2' for s in searchers.values()),'AVX2')


def prepare(lease):
    global book, blocked, identity
    dest = BASE/'protocol.json'
    if dest.exists():
        saved = read(dest)
        require(sha256_file(BASE/'blocked.json')==saved['history'],'history')
        blocked = set(read(BASE/'blocked.json'))
    else:
        require(lease is not None,'protocol absent')
        expansion = BASE.parent/'explore-v1'
        require((expansion/'summary.json').exists(),'exploration not verified')
        prior = read(expansion/'protocol.json')
        require(sha256_file(expansion/'blocked.json')==prior['history'],'history changed')
        blocked = set(read(expansion/'blocked.json'))
        for op in prior['book']:
            blocked.update(_family(Position.from_dict(s)) for s in replay(op['log'])[9:])
        for j,path in enumerate(sorted(expansion.glob('game-*.json'))):
            d = read(path)['data']
            blocked.update(_family(Position.from_dict(s)) for s in replay(d['log'])[9:])
            if j%50==0 and lease.pulse(stage='exclude',done=j):
                return False
        for item in read(FIT/'pools.json').values():
            blocked.update(r['family'] for r in read(_binding(ROOT,item['ref'])))
        _write(BASE/'blocked.json',sorted(blocked))
    book = make_openings(dict(opening_seed=CFG['seed'],opening_plies=16,
                        opening_count=CFG['families']+CFG['reserve']),blocked)['games']
    protocol = dict(binding=binding,history=sha256_file(BASE/'blocked.json'),book=book)
    identity = fingerprint(protocol)
    if dest.exists():
        require(fingerprint(saved)==identity,'protocol changed')
    else:
        _write(dest,protocol)
    return True


def sides(i):
    pair = PAIRS[i%WIDTH//2]
    return pair if (i+i//WIDTH)%2==0 else pair[::-1]


def path(i):
    return BASE/f'game-{i:04}.json'


def play(i):
    players = sides(i)
    game = Game.replay(book[i//WIDTH]['log'])
    turns = []
    err = BASE/f'misty-{i}-{time.time_ns()}.stderr'
    with (Misty(binary,err) if 'D4' in players else nullcontext()) as m:
        while adjudicate(game.position) is None:
            if (BASE/'STOP').exists():
                return
            p = game.position
            actor = players[int(p.side==-1)]
            if actor=='D4':
                d = dict(result=m.choose(p,D4))
            else:
                d = TRIAL.measure(p,None,searchers[actor],'simd-native',LIMIT)
                d['arm'] = 'simd-native'
            require(d['result']['completed_depth']>0,'zero depth')
            turns.append(dict(actor=actor,**d))
            game.push(Move(*d['result']['move']))
        item = dict(run=identity,id=i,sides=list(players),log=game.to_dict(),turns=turns,
                    handshake=m.handshake if m else [],cpu=sorted(os.sched_getaffinity(0)))
    item['overlap'] = any(_family(Position.from_dict(s)) in blocked for s in replay(item['log'])[9:])
    _write(path(i),dict(data=item,sha256=fingerprint(item)))


def load(i):
    rec = read(path(i))
    item = rec['data']
    require(fingerprint(item)==rec['sha256'] and item['run']==identity and item['id']==i,'binding')
    return item


def audit_move(state,d,name):
    require(d['arm']=='simd-native','engine')
    r = TRIAL.audit_decision(state,d,LIMIT,portable[name],native,name=name)
    require(r['stop_reason']!='time_budget','unexpected clock stop')


def verify(i):
    item = load(i)
    log = item['log']
    op = book[i//WIDTH]['log']
    off = len(op['moves'])
    states = replay(log)
    require(item['sides']==list(sides(i)) and log['initial']==op['initial']
            and log['moves'][:off]==op['moves'] and log['result']
            and len(item['turns'])==len(states)-1-off,'game')
    if 'D4' in sides(i):
        require('id name MistyJungle 0.0.7' in item['handshake'],'opponent')
    for j,d in enumerate(item['turns'],off):
        state = states[j]
        name = sides(i)[int(state['side']==-1)]
        r = d['result']
        require(d['actor']==name and r['move']==log['moves'][j]['move'],'decision')
        if name=='D4':
            p = Position.from_dict(state)
            parsed = parse_reply(r['response_lines'],p,D4)
            require(all(r[k]==v for k,v in parsed.items()) and r['request_fen']==fen(p)
                    and r['request_go']=='go depth 4 movetime 0 nodes 200000 noise 0 seed 1729'
                    and r['reps_supplied'] is False,'Misty')
        else:
            audit_move(state,d,name)
    require(item['overlap']==any(_family(Position.from_dict(s)) in blocked
                                 for s in states[9:]),'collision')
    a,b = PAIRS[i%WIDTH//2]
    side = 1 if sides(i)[0]==a else -1
    return dict(id=i,family=i//WIDTH,pair=a+'/'+b,side=side,
                score=(1+side*log['result']['winner'])/2,reason=log['result']['reason'],
                turns=len(item['turns']),overlap=item['overlap'])


def summarize(rows):
    require(len(rows)%WIDTH==0,'incomplete')
    accepted = [k for k in range(len(rows)//WIDTH)
                if not any(r['overlap'] for r in rows[k*WIDTH:(k+1)*WIDTH])]
    require(len(accepted)==CFG['families'],'family count')
    idx = np.random.default_rng(CFG['bootstrap']).integers(0,len(accepted),(20000,len(accepted)))
    def stats(v):
        return dict(mean=float(v.mean()),ci=np.quantile(v[idx].mean(axis=1),[.025,.975]).tolist())
    scores,out,delta = {},{},{}
    for a,b in PAIRS:
        key = a+'/'+b
        x = np.array([r['score'] for r in rows if r['pair']==key and r['family'] in accepted])
        scores[key] = x.reshape(-1,2).mean(axis=1)
        out[key] = dict(**stats(scores[key]),wdl=[int(sum(x==s)) for s in (1,.5,0)])
    for opponent in ('M1','H0','D4'):
        for other in ('768','3072','old'):
            delta[opponent+'-vs-'+other] = stats(scores['8192/'+opponent]-scores[other+'/'+opponent])
    return dict(identity=identity,accepted=accepted,results=out,delta=delta,games=rows)


def run(lease):
    with pool(mp.get_context('fork'),CFG['cores']) as workers:
        start,end = 0,CFG['families']
        while start<end:
            require(end<=len(book),'reserve exhausted')
            pending = {workers.submit(play,i) for i in range(start*WIDTH,end*WIDTH) if not path(i).exists()}
            try:
                while pending:
                    done,pending = wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                    if lease.pulse(stage='games',done=len(list(BASE.glob('game-*.json'))),total=end*WIDTH):
                        return
                rejected = sum(any(load(i)['overlap'] for i in range(k*WIDTH,(k+1)*WIDTH))
                               for k in range(end))
                start,end = end,CFG['families']+rejected
            except BaseException:
                lease.stop.touch()
                raise
    lease.pulse(stage='played',raw=end*WIDTH)


def main(action):
    global binding
    setup()
    for name,s in searchers.items():
        state = read(RUNS/'e0-v1/cases.json')['roots'][0]['position']
        d = TRIAL.measure(Position.from_dict(state),None,s,'simd-native',LIMIT)
        audit_move(state,dict(arm='simd-native',**d),name)
    if action=='smoke':
        return
    require(action in ('run','verify') and not subprocess.check_output(
        ['git','status','--porcelain'],cwd=ROOT),'runtime')
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    binding = dict(revision=revision,config=CFG,models=native['models'],library=native['library'],
                   pairs=PAIRS,misty=BINARY,tier=D4,python=sys.version)
    if action=='run':
        with Session(BASE,fingerprint(binding),CFG['seconds']) as lease:
            if prepare(lease):
                run(lease)
    else:
        require(read(BASE/'status.json')['state']=='completed','incomplete')
        prepare(None)
        with mp.get_context('fork').Pool(len(CFG['cores'])) as workers:
            n = len(list(BASE.glob('game-*.json')))
            summary = summarize(workers.map(verify,range(n),chunksize=1))
        out = BASE/'summary.json'
        if out.exists():
            require(summary==read(out),'summary changed')
        else:
            _write(out,summary)
        print('verified',n,summary['results'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
