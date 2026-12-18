"""C19 external validation: common paired book, immutable candidate weights."""
import hashlib
import os
import sys
import time
from statistics import mean
import numpy as np

from . import c19, c19_p0 as p0, engine_v2_field as f
from .c19 import old, ev, checked, ref, read, require, immutable, Session

BASE = c19.BASE/'external'
PLAYERS = ['H0','M1','B1745','B1746']
COUNTS = {'T100':32,'D10':16,'M5':8}
WIDTH = 8
CORES = tuple(range(0,24,2))


def history():
    path = p0.BASE/'1746/internal'
    require(ref(path/'protocol.json')['sha256']=='7e9b8c365e5c183eba52e1aed38be1a620d688b79789849ea8f0126822dd9dfe'
            and ref(path/'summary.json')['sha256']=='903eecf785f5d8c79a88974a1bc89076763cc733c37866c7f4ba36b14f278d92','P0 evidence')
    return read(path/'protocol.json')['blocked'],[r['ref'] for r in read(checked(read(path/'summary.json')['records']))]


def clock(row, actor, turns):
    tier = row['tier']
    if actor=='misty':
        return f.TIER if tier=='T100' else dict(depth=24,movetime=30000,nodes=5000000)
    require(actor in PLAYERS,'invalid player')
    if tier=='T100':
        return dict(time_limit=.1,max_nodes=2000000)
    opp = [t['result']['seconds'] for t in turns if t['actor']!=actor]
    own = [t['elapsed'] for t in turns if t['actor']==actor]
    allowance = (mean(opp) if opp else (2.9 if tier=='M5' else .18)) if len(own)==len(opp) else 0.
    ms = max(50,min(10000,round(1000*(sum(opp)+allowance-sum(own)))))
    return dict(time_limit=ms/1000,max_nodes=20000000)


class Trial:
    @staticmethod
    def measure(p, model, engine, arm, limits):
        start = time.perf_counter()
        result = engine.search(p,**limits).to_dict()
        return dict(result=result,elapsed=time.perf_counter()-start,native_identity=engine.identity)

    @staticmethod
    def audit_decision(state,d,limits,portable,proto,name):
        ev.assets.audit_bound(state,d,limits,portable,ev.IDENTITIES[name],
                              512-len(proto['unsafe_columns'][name]))


class Blocked(set):
    def __contains__(self, raw):
        return super().__contains__(hashlib.sha256(raw.encode()).hexdigest())


def setup():
    binding = p0.setup(1745,False)
    source = c19.stage(1746)/'fit/models.json'
    require(ref(source)['sha256']==p0.ROSTERS[1746],'second roster')
    second = read(source)['blend']
    for key in ('models','unsafe_columns'):
        values = ev.NATIVE[key]
        values['B1745'] = values.pop('blend')
        values.pop('terminal')
        values['B1746'] = second['unsafe'] if key=='unsafe_columns' else {k:second[k] for k in ('source','artifact')}
    f.binary = checked(f.BINARY)
    require(f.subprocess.check_output(['git','rev-parse','HEAD'],cwd=f.DROOT,text=True).strip()
            ==f.CFG['teacher_revision'],'teacher checkout')
    f._binding(f.DROOT,f.TEACHER['model'])
    require(f.sha256_file(f.DROOT/read(f.BUILD)['binary'])==read(f.BUILD)['binary_sha256'],'teacher binary')
    ev.IDENTITIES = {k:ev.assets.expected_identity(ev.NATIVE,'avx2',k) for k in PLAYERS}
    f.searchers,f.portable,f.protocols = {},{},{}
    for name in PLAYERS:
        src = ev.NATIVE['models'][name]['source']
        checked(src)
        checked(ev.NATIVE['models'][name]['artifact'])
        engine = ev.assets.make_searcher(ev.assets.evaluator(old.ROOT,ev.NATIVE,name),ev.HASH)
        require(engine.identity==ev.IDENTITIES[name],'native identity')
        f.searchers[name] = engine
        f.protocols[name] = ev.NATIVE
        f.portable[name] = ev.assets.portable_model(old.ROOT,src['path'],src['sha256'])
    f.TRIAL = Trial()
    f.clock_policy = clock
    f.WIDTH = WIDTH
    return dict(revision=binding['revision'],sources=binding['sources'],models=ev.NATIVE['models'],
                library=ev.NATIVE['library'],players=PLAYERS,identities=ev.IDENTITIES,
                misty=f.BINARY,t100=f.TIER,teacher=f.TEACHER,build=f.sha256_file(f.BUILD),
                counts=COUNTS,cores=list(CORES))


def schedule(tier,n):
    opponent = 'D10' if tier=='D10' else 'misty'
    rows = []
    for k in range(n):
        for j in range(4):
            model = PLAYERS[(j+k)%4]
            for side in [1,-1]:
                seats = [model,opponent]
                rows.append(dict(tier=tier,model=model,side=side,seats=seats if side==1 else seats[::-1]))
    return rows


def smoke():
    setup()
    f.BASE = BASE/'smoke'
    f.BASE.mkdir(parents=True,exist_ok=True)
    g = f.Game.replay(read(p0.BASE/'1746/internal/book.json')['games'][0]['log'])
    for name in PLAYERS:
        lim = clock({'tier':'T100'},name,[])
        d = Trial.measure(g.position,None,f.searchers[name],None,lim)
        d['arm'] = 'simd-native'
        Trial.audit_decision(g.position.to_dict(),d,lim,f.portable[name],ev.NATIVE,name)
    with f.Misty(f.binary,f.BASE/'misty.stderr') as m:
        for tier in ('T100','M5'):
            print(tier,m.choose(g.position,clock({'tier':tier},'misty',[]))['nodes'],flush=True)
    print('D10',f.ask(g,0,0)['seconds'],flush=True)


def audit_game(i):
    item = f.load(i)
    require(f.check(item,i,True)==item['overlap'],'collision audit')
    row = f.schedule[i]
    model = row['model']
    ours = [t for t in item['turns'] if t['actor']==model]
    opp = [t['result'] for t in item['turns'] if t['actor']!=model]
    require(item['cpu'][0] in f.CFG['gpu_cores' if row['tier']=='D10' else 'cores']
            and len(item['cpu'])==1,'core')
    return dict(id=i,model=model,family=i//WIDTH,side=row['side'],overlap=item['overlap'],
                outcome=item['outcome']['winner']*row['side'],reason=item['outcome']['reason'],
                ours=sum(t['elapsed'] for t in ours),opp=sum(t['seconds'] for t in opp),
                our_moves=len(ours),opp_moves=len(opp),full=sum(t.get('nodes',0)>=5000000 for t in opp),
                source=ref(f.path(i)))


def stats(rows,accepted):
    rng = np.random.default_rng(76033)
    idx = rng.integers(0,len(accepted),(20000,len(accepted)))
    def ci(vals):
        return np.quantile(vals[idx].mean(1),[.025,.975]).tolist()
    result,scores = {},{}
    for model in PLAYERS:
        games = [g for g in rows if g['model']==model and g['family'] in accepted]
        require([(g['family'],g['side']) for g in games]==[(k,s) for k in accepted for s in [1,-1]],'pairing')
        outcomes = np.array([g['outcome'] for g in games])
        x = scores[model] = (1+outcomes.reshape(-1,2).mean(axis=1))/2
        totals = {k:sum(g[k] for g in games) for k in ('ours','opp','our_moves','opp_moves','full')}
        result[model] = dict(wdl=[int((outcomes==v).sum()) for v in [1,0,-1]],score=float(x.mean()),
                             ci95=ci(x),totals=totals)
    blended = (scores['B1745']+scores['B1746'])/2
    for model in ['M1','H0']:
        diff = blended-scores[model]
        result['blend_minus_'+model] = dict(delta=float(diff.mean()),ci95=ci(diff))
    return result


def run(tier):
    binding = setup()
    if tier=='book':
        with Session(BASE/'book',old.digest(binding),900) as lease:
            c19.prepare(BASE/'book',lease,binding,75700000,64,history)
        return
    proto = read(BASE/'book/protocol.json')
    require(proto['binding']==binding,'frozen environment changed')
    f.book = read(checked(proto['book']))['games']
    f.blocked = Blocked(read(checked(proto['blocked'])))
    f.BASE = BASE/tier
    f.schedule = schedule(tier,len(f.book))
    f.CFG = dict(f.CFG,cores=CORES,gpu_cores=CORES[:4],families=COUNTS[tier])
    f.identity = old.digest([proto,tier])
    with Session(f.BASE,f.identity,10800) as lease:
        if not (f.BASE/'accepted.json').exists():
            f.run(lease)
            if lease.stop.exists():
                return
        n = len(list(f.BASE.glob('game-*.json')))
        rows = []
        with f.pool(f.mp.get_context('fork'),CORES) as pool:
            for r in pool.map(audit_game,range(n)):
                rows.append(r)
                if lease.pulse(stage='audit',done=len(rows),total=n):
                    return
        accepted = [k for k in range(n//WIDTH) if not any(r['overlap'] for r in rows[k*WIDTH:(k+1)*WIDTH])]
        require(n%WIDTH==0 and len(accepted)==COUNTS[tier] and accepted==read(f.BASE/'accepted.json')
                and accepted[-1]==n//WIDTH-1,'selection')
        immutable(f.BASE/'records.json',rows)
        immutable(f.BASE/'summary.json',dict(raw=n,valid=len(accepted)*WIDTH,accepted=accepted,
            decisions=sum(g['our_moves']+g['opp_moves'] for g in rows),records=ref(f.BASE/'records.json'),
            result=stats(rows,accepted)))


if __name__=='__main__':
    action = sys.argv[1]
    if action=='smoke':
        smoke()
    elif action=='summary':
        immutable(BASE/'summary.json',{t:read(BASE/t/'summary.json') for t in COUNTS})
    else:
        run(action)
