"""C19 phase 1. Each invocation runs one isolated stage under a frozen checkout."""
import sys
from collections import Counter
import numpy as np
from . import c18_train as fit
from .c18_train import old, ev, require, checked, ref, read, immutable, Session
from .c15_metrics import select_families

BASE = old.ROOT/'artifacts/runs/rl-c19'
HISTORY = fit.MATCH
SEEDS = (1745,1746)
PAIRS = [['blend','M1'],['blend','terminal']]
ARMS = {'blend':.5,'terminal':0.}
C = BASE/'collect'


def stage(seed):
    return BASE/str(seed)


def prior():
    proto,summary = HISTORY/'protocol.json', HISTORY/'summary.json'
    require(ref(proto)['sha256']=='8bd425fbebc0cabb92091073b8f944e7b0154847b008914450a2f6e8c1e7b62f'
            and ref(summary)['sha256']=='f9c2de08536944d37dc3cfcc1dd721c773c28f3c7872894bed0569ba6b69f50e','C18 history')
    return read(proto)['blocked'],[r['ref'] for r in read(checked(read(summary)['records']))]


def prepare(folder, lease, binding, start, count, history):
    path = folder/'protocol.json'
    if not path.exists():
        base,refs = history()
        blocked = set(read(checked(base)))
        with ev.workers('history') as pool:
            for i,keys in enumerate(pool.map(ev.history_file,refs),1):
                blocked.update(keys)
                if i%100==0 and lease.pulse(stage='history',done=i,total=len(refs)):
                    return None
        book = old.openings(start,count,blocked,lease,'openings')
        if not book:
            return None
        old._write(folder/'book.json',book)
        old._write(folder/'blocked.json',sorted(blocked))
        immutable(path,dict(binding=binding,book=ref(folder/'book.json'),
                            history=old.digest([base,refs]),blocked=ref(folder/'blocked.json')))
    proto = read(path)
    require(proto['binding']==binding,'protocol drift')
    return proto


def collect(smoke):
    folder = BASE/'probe' if smoke else C
    old.BASE = folder
    old.CFG = dict(old.CFG,conditions=[x for x in old.CFG['conditions'] if x['M1']==8192],
                   families=1 if smoke else 128)
    old.WIDTH = 4
    binding = old.binding()
    binding.update(run=fit.protocol(),conditions=old.CFG['conditions'],families=old.CFG['families'])
    with Session(folder,old.digest(binding),3600) as lease:
        if smoke:
            def history():
                return prior()[0],[]
        else:
            history = prior
        proto = prepare(folder,lease,binding,74990000 if smoke else 75000000,
                        8 if smoke else 192,history)
        if not proto:
            return
        old.PROTO = proto
        old.BLOCKED = set(read(checked(proto['blocked'])))
        if not (folder/'played.json').exists():
            old.run_batch(lease)
            if lease.stop.exists():
                return
            immutable(folder/'played.json',len(list(folder.glob('game-*.json'))))
        n = read(folder/'played.json')
        old.PORTABLE = {k:ev.assets.portable_model(old.ROOT,v['source']['path'],v['source']['sha256'])
                        for k,v in binding['models'].items()}
        rows = []
        with ev.workers('audit') as pool:
            for row in pool.map(old.audit_game,range(n)):
                rows.append(row)
                if len(rows)%8==0 and lease.pulse(stage='audit',done=len(rows),total=n):
                    return
        accepted,excluded = select_families(rows,old.CFG)
        immutable(folder/'source.json',dict(accepted=accepted,excluded=excluded,
            refs=[ref(old.game_path(i)) for i in range(n)],decisions=sum(r['counts']['turns'] for r in rows)))


def sample(groups):
    rng = np.random.default_rng(74991)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(g)
    unique = {}
    for j in range(max(map(len,groups))):
        for g in groups:
            if j<len(g):
                unique.setdefault(g[j]['family'],g[j])
        if len(unique)>=8192:
            break
    return list(unique.values())[:8192]


def data():
    src = read(C/'source.json')
    refs = [r for i,r in enumerate(src['refs']) if i//4 in src['accepted']]
    require(len(refs)==512,'source size')
    with ev.workers('history') as pool:
        groups = list(pool.map(fit.extract,refs))
    rows = sample(groups)
    require(len(rows)==8192 and len({r['game']//4 for r in rows})==128,'source coverage')
    immutable(BASE/'roots.json',rows)


def configure(seed,smoke):
    fit.BASE = BASE/'probe-training' if smoke else stage(seed)
    fit.FIT = fit.BASE/'fit'
    fit.SEED,fit.ARMS,fit.PAIRS = seed,ARMS,PAIRS


def train(seed,smoke):
    configure(seed,smoke)
    if smoke:
        rows = read(old.ROOT/'artifacts/runs/rl-c18/v1/pool.json')['rows'][:64]
    else:
        if not (BASE/'roots.json').exists():
            data()
        rows = read(BASE/'roots.json')
    fit.BASE.mkdir(exist_ok=True,parents=True)
    order = np.random.default_rng(seed).permutation(len(rows)).tolist()
    immutable(fit.BASE/'pool.json',dict(rows=rows,order=order))
    fit.train(smoke)


def setup(seed,smoke):
    configure(seed,smoke)
    folder = fit.BASE/('smoke' if smoke else 'fit')
    binding = fit.protocol()
    trained = read(folder/'protocol.json')
    status = read(folder/'status.json')
    require(status['state']=='completed' and status['identity']==old.digest(trained)
            and trained['smoke']==smoke and all(trained[k]==v for k,v in binding.items()),'train protocol')
    pool = read(fit.BASE/'pool-ref.json')
    rows = read(checked(pool))['rows']
    if not smoke:
        require(rows==read(BASE/'roots.json'),'pool alignment')
    ev.NATIVE = ev.assets.frozen_binding(old.ROOT,ev.HASH,'M1')
    require(ev.NATIVE['models']['M1']['source']==ev.CFG['start_model']
            and ev.NATIVE['library']==trained['library'],'M1')
    models = read(folder/'models.json')
    require(set(models)==set(ARMS),'arms')
    for name,item in models.items():
        p = item['provenance']
        require(p['binding']==old.digest([status['identity'],pool,name]) and p['seed']==seed and
                p['step']==(2 if smoke else 512) and p['start']==ev.CFG['start_weights_sha256']
                and item==read(folder/name/'result.json'),'export')
        ev.NATIVE['models'][name] = {k:item[k] for k in ('source','artifact')}
        ev.NATIVE['unsafe_columns'][name] = item['unsafe']
        for source in ev.NATIVE['models'][name].values():
            checked(source)
    ev.IDENTITIES = {n:ev.assets.expected_identity(ev.NATIVE,'avx2',n) for n in ('M1',*models)}
    ev.BASE,ev.PAIRS,ev.WIDTH = fit.BASE/'internal',PAIRS,4
    ev.EV = dict(families=1 if smoke else 400,opening_plies=16,bootstrap_seed=75000+seed)
    require(ev.PROFILE.as_dict()['nodes']==3072,'budget')
    binding.update(roster=ref(folder/'models.json'),identities=ev.IDENTITIES,profile=ev.PROFILE.as_dict(),evaluation=ev.EV)
    return binding


def previous(seed,smoke):
    if smoke:
        return prior()[0],[]
    if seed==SEEDS[0]:
        return read(C/'protocol.json')['blocked'],read(C/'source.json')['refs']
    path = stage(SEEDS[0])/'internal'
    return read(path/'protocol.json')['blocked'],[r['ref'] for r in read(checked(read(path/'summary.json')['records']))]


def audit(i):
    path = ev.BASE/f'audit-{i:04}.json'
    if path.exists():
        packet = read(path)
        row = packet['row']
        require(packet['key']==old.digest([ev.ID,row]) and row['id']==i and row['ref']==ref(ev.path(i)),'audit drift')
        return row
    row = ev.audit(i)
    old._write(path,dict(row=row,key=old.digest([ev.ID,row])))
    return row


def match(seed,smoke):
    binding = setup(seed,smoke)
    run_match(binding,74991000 if smoke else 75100000+100000*SEEDS.index(seed),
              8 if smoke else 560,lambda:previous(seed,smoke))


def run_match(binding,start,count,history):
    folder = ev.BASE
    with Session(folder,old.digest(binding),4800) as lease:
        proto = prepare(folder,lease,binding,start,count,history)
        if not proto:
            return
        ev.ID = old.digest(proto)
        ev.BLOCKED = set(read(checked(proto['blocked'])))
        ev.BOOK = read(checked(proto['book']))['games']
        if not (folder/'accepted.json').exists():
            ev.batch(lease)
            if lease.stop.exists():
                return
        ev.init_portable()
        n = len(list(folder.glob('game-*.json')))
        rows = []
        with ev.workers('audit') as pool:
            for row in pool.map(audit,range(n)):
                rows.append(row)
                if len(rows)%8==0 and lease.pulse(stage='audit',done=len(rows),total=n):
                    return
        summary = ev.summarize(rows)
        immutable(folder/'records.json',rows)
        summary['records'] = ref(folder/'records.json')
        immutable(folder/'summary.json',summary)
        print(summary['comparisons'],flush=True)


def summarize(base=BASE,pairs=PAIRS,rng_seed=75019):
    summaries = []
    games = []
    fit.protocol()
    for seed in SEEDS:
        path = base/str(seed)/'internal'
        summary = read(path/'summary.json')
        require(summary['valid']==1600 and read(path/'status.json')['state']=='completed','incomplete')
        summaries.append(summary)
        games.append(read(checked(summary['records'])))
    rng = np.random.default_rng(rng_seed)
    result = []
    for j,pair in enumerate(pairs):
        counts = Counter()
        means,boot = [],np.zeros(20000)
        for rows,summary in zip(games,summaries):
            vals = np.array([[rows[k*4+j*2+c]['outcome'] for c in (0,1)] for k in summary['accepted']])
            counts.update(vals.ravel().tolist())
            scores = (1+vals.mean(1))/2
            means.append(float(scores.mean()))
            for i in range(0,len(boot),500):
                boot[i:i+500] += rng.choice(scores,(500,len(scores))).mean(1)/2
        ci = np.quantile(boot,[.025,.975]).tolist()
        result.append(dict(pair=pair,wdl=[counts[k] for k in (1,0,-1)],per_seed=means,
                           score=float(np.mean(means)),ci95=ci,passed=ci[0]>.5 and min(means)>.5))
    immutable(base/'summary.json',dict(comparisons=result,confirmed=all(r['passed'] for r in result),
              valid=3200,raw=sum(s['raw'] for s in summaries),decisions=sum(s['decisions'] for s in summaries),
              roots=ref(BASE/'roots.json'),seeds=[ref(base/str(s)/'internal/summary.json') for s in SEEDS]))
    print(result,flush=True)


if __name__=='__main__':
    op = sys.argv[1]
    if op=='summary':
        summarize()
    else:
        probe = sys.argv[2]=='probe'
        seed = SEEDS[0] if probe else int(sys.argv[2])
        require(seed in SEEDS,'unknown seed')
        if op=='collect':
            collect(probe)
        else:
            {'train':train,'match':match}[op](seed,probe)
