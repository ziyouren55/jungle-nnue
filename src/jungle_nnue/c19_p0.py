"""C19 follow-up: frozen terminal vs parent and blend vs supervised baseline."""
import sys
from . import c19
from .c19 import SEEDS, ev, fit, old, ref, read, checked, require

BASE = c19.BASE/'p0'
PAIRS = [['terminal','M1'],['blend','H0']]
ROSTERS = {
    1745:'478f46a650f60538b8e51a03ecc510fc808085679e97857a9dc4bf888a46662b',
    1746:'b7a0f2d32717fbfbadb51e8efb08dd872d08a67b8e3fa6ee5527c6c7a25cc423',
}


def history(seed):
    if seed==SEEDS[0]:
        path = c19.stage(SEEDS[-1])/'internal'
        require(ref(path/'protocol.json')['sha256']=='6f53e71a3714d75aafea95d01b59f1133a23af2c3b4bc331e1038d7d5382a232'
                and ref(path/'summary.json')['sha256']=='699e5d475d0b0275c94832b0e6ff06d4d14b4dc84bbbbac8e6babfe52bfcd908','primary history')
    else:
        path = BASE/str(SEEDS[0])/'internal'
    summary = read(path/'summary.json')
    rows = read(checked(summary['records']))
    require(summary['valid']==1600 and len(rows)==summary['raw'],'history size')
    return read(path/'protocol.json')['blocked'],[r['ref'] for r in rows]


def setup(seed,smoke):
    folder = c19.stage(seed)/'fit'
    binding = fit.protocol()
    roster = ref(folder/'models.json')
    require(roster['sha256']==ROSTERS[seed],'frozen weights changed')
    models = read(checked(roster))
    require(set(models)==set(c19.ARMS),'arms')
    ev.NATIVE = ev.assets.frozen_binding(old.ROOT,ev.HASH,'M1')
    teacher = ev.assets.frozen_binding(old.ROOT,ev.HASH,'H0')
    require(ev.NATIVE['library']==teacher['library']==read(folder/'protocol.json')['library']
            and ev.NATIVE['models']['M1']['source']==ev.CFG['start_model']
            and teacher['models']['H0']['source']['sha256']=='aa351f251150557940430b02985008196c25fb3817772a05a779dd813ff4ea4d','baseline')
    for key in ('models','unsafe_columns'):
        ev.NATIVE[key]['H0'] = teacher[key]['H0']
    for name,item in models.items():
        p = item['provenance']
        require(p['seed']==seed and p['step']==512 and p['start']==ev.CFG['start_weights_sha256']
                and item==read(folder/name/'result.json'),'model drift')
        ev.NATIVE['models'][name] = {k:item[k] for k in ('source','artifact')}
        ev.NATIVE['unsafe_columns'][name] = item['unsafe']
    for name in ('M1','H0',*models):
        for source in ev.NATIVE['models'][name].values():
            checked(source)
    ev.IDENTITIES = {n:ev.assets.expected_identity(ev.NATIVE,'avx2',n) for n in ('M1','H0',*models)}
    ev.BASE = BASE/('probe' if smoke else str(seed))/'internal'
    ev.PAIRS,ev.WIDTH = PAIRS,4
    ev.EV = dict(families=1 if smoke else 400,opening_plies=16,bootstrap_seed=76000+seed)
    require(ev.PROFILE.as_dict()['nodes']==3072,'budget')
    return dict(revision=binding['revision'],sources=binding['sources'],python=binding['python'],
                library=ev.NATIVE['library'],roster=roster,identities=ev.IDENTITIES,seed=seed,
                profile=ev.PROFILE.as_dict(),evaluation=ev.EV,pairs=PAIRS)


if __name__=='__main__':
    op = sys.argv[1]
    if op=='summary':
        c19.summarize(BASE,PAIRS,76019)
    else:
        smoke = op=='probe'
        seed = SEEDS[0] if smoke else int(op)
        require(seed in SEEDS,'seed')
        binding = setup(seed,smoke)
        first = 75300000 if smoke else 75400000+100000*SEEDS.index(seed)
        c19.run_match(binding,first,8 if smoke else 560,
                      lambda: (history(seed)[0],[]) if smoke else history(seed))
