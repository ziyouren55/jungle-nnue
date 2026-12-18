"""C18 internal paired evaluation. Configure the existing C17 game/audit workers."""
import numpy as np
from .c18_train import (old, ev, MATCH, PREV, FIT, BASE, STEPS, ARMS, PAIRS,
                        require, checked, ref, read, immutable, protocol, Session)

ROSTER = '28ff5a7438b4f8f7b450a381b9177003503572fd5b67608dbba3b2d112309b72'
TRAIN = 'dd45bb41f836c15cbd57a8b54b403f8018f09e1c'


def setup():
    binding = protocol()
    fit = read(FIT/'protocol.json')
    status = read(FIT/'status.json')
    require(status['state']=='completed' and status['identity']==old.digest(fit)
            and fit['revision']==TRAIN and not fit['smoke'], 'fit revision')
    for k in ('config','source','holdout','seed','arms','steps','pairs'):
        require(binding[k]==fit[k], 'fit contract')
    for path,sha in fit['sources'].items():
        require(binding['sources'][path]==sha,'training code drift')
    models = ref(FIT/'models.json')
    require(models['sha256']==ROSTER, 'roster hash')
    roster = read(checked(models))
    require(set(roster)==set(ARMS),'arms')
    ev.NATIVE = ev.assets.frozen_binding(old.ROOT,ev.HASH,'M1')
    require(ev.NATIVE['models']['M1']['source']==ev.CFG['start_model']
            and ev.NATIVE['library']==fit['library'], 'backend')
    pool = read(BASE/'pool-ref.json')
    checked(pool)
    for name,item in roster.items():
        p = item['provenance']
        require(p['binding']==old.digest([status['identity'],pool,name]) and
                p['step']==STEPS and p['start']==ev.CFG['start_weights_sha256']
                and item==read(FIT/name/'result.json'), 'weights')
        ev.NATIVE['models'][name] = {k:item[k] for k in ('source','artifact')}
        ev.NATIVE['unsafe_columns'][name] = item['unsafe']
        for source in ev.NATIVE['models'][name].values():
            checked(source)
    ev.IDENTITIES = {n:ev.assets.expected_identity(ev.NATIVE,'avx2',n) for n in ('M1',*roster)}
    ev.BASE,ev.PAIRS,ev.WIDTH = MATCH,PAIRS,2*len(PAIRS)
    ev.EV = dict(families=128,opening_plies=16,bootstrap_seed=74880)
    require(ev.PROFILE.as_dict()['nodes']==3072,'search budget')
    binding.update(roster=models,identities=ev.IDENTITIES,profile=ev.PROFILE.as_dict(),evaluation=ev.EV)
    return binding


def prepare(binding,lease):
    path = MATCH/'protocol.json'
    if not path.exists():
        require(ref(PREV/'protocol.json')['sha256']=='bf0510829b598e343fed7fb8d537509f314dbc518713682a002ada746c2f0242'
                and ref(PREV/'summary.json')['sha256']=='ab3f8a853288f1b1c70020b7b3295e45d31618feb7f2d2e20d27727a98dc673d','history')
        blocked = set(read(checked(read(PREV/'protocol.json')['blocked'])))
        records = read(checked(read(PREV/'summary.json')['records']))
        require(len(records)==408, 'coverage')
        with ev.workers('history') as pool:
            for keys in pool.map(ev.history_file,[r['ref'] for r in records]):
                blocked.update(keys)
        book = old.openings(74880000,192,blocked,lease,'openings')
        if not book:
            return False
        old._write(MATCH/'book.json',book)
        old._write(MATCH/'blocked.json',sorted(blocked))
        immutable(path,dict(binding=binding,blocked=ref(MATCH/'blocked.json'),book=ref(MATCH/'book.json')))
    proto = read(path)
    require(proto['binding']==binding,'binding')
    ev.BLOCKED = set(read(checked(proto['blocked'])))
    ev.BOOK = read(checked(proto['book']))['games']
    ev.ID = old.digest(proto)
    return True


def main():
    binding = setup()
    if not (MATCH/'accepted.json').exists():
        with Session(MATCH,old.digest(binding),2400) as lease:
            if prepare(binding,lease):
                ev.batch(lease)
        if read(MATCH/'status.json')['state']!='completed':
            return
    else:
        require(prepare(binding,None),'protocol')
    ev.init_portable()
    n = len(list(MATCH.glob('game-*.json')))
    rows = []
    with ev.workers('audit') as pool:
        for row in pool.map(ev.audit,range(n)):
            rows.append(row)
            if len(rows)%32==0:
                print('audit',len(rows),n,flush=True)
    summary = ev.summarize(rows)
    for j,c in enumerate(summary['comparisons']):
        scores = np.array([sum((rows[k*ev.WIDTH+j*2+i]['outcome']+1)/4 for i in (0,1))
                           for k in summary['accepted']])
        c['family_sd'] = float(scores.std(ddof=1))
    immutable(MATCH/'records.json',rows)
    summary['records'] = ref(MATCH/'records.json')
    immutable(MATCH/'summary.json',summary)
    print(summary['comparisons'],flush=True)


if __name__=='__main__':
    main()
