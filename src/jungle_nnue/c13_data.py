"""Build sealed whole-component holdouts and equal-quota BrainKing samplers."""
from collections import Counter,defaultdict
from .c13_pipeline import (BASE,ROOT,CFG,D,P,C12,PARENT,read,read_jsonl,guard,progress,
                           _family,Position,bound,_write,_binding,write_rows,hashlib,random)
from .data.grouping import GameGroups
from .engine.game import position_hash
from .engine.context import observation
from .c3_training import verify_observation

NEW=ROOT/'artifacts/data/brainking-expansion/2026-12-14-v1'
EXP=NEW.parent/'2026-12-07-v1/combined-training-expanded-v1'
MIX=ROOT/'artifacts/data/brainking-npz-mixed/2026-12-07-v1'


def scan(path):
    for j,r in enumerate(read_jsonl(path)):
        if j%2048==0:
            guard()
            progress(file=path.parent.name+'/'+path.name,rows=j)
        yield r


def sources():
    pack=NEW/'prepared-v1/manifest.json'
    assert bound(ROOT,pack)['sha256']==CFG['prepare']
    meta=read(pack)
    mixed=read(_binding(ROOT,PARENT['supervised_manifest']))
    assert read(MIX/'manifest.json')==mixed
    for k,h in meta['input_sha256'].items():
        guard()
        _binding(ROOT,dict(path=k,sha256=h))
    expanded=read(EXP/'manifest.json')
    assert mixed['teacher_spec']==expanded['teacher_spec']
    for root,man in ((EXP,expanded),(MIX,mixed)):
        for v in man['splits'].values():
            assert bound(ROOT,root/v['path'])['sha256']==v['sha256']
    latest=NEW/'cuda-labels-v1/labeled-expansion.jsonl'
    assert bound(ROOT,latest)['sha256']==CFG['teacher']
    graph=GameGroups()
    audit={}
    files=[ROOT/k for k in meta['input_sha256'] if k.endswith('observations.jsonl')]
    last=pack.parent/'audit-observations.jsonl'
    assert bound(ROOT,last)['sha256']==meta['files'][last.name]['sha256']
    for path in files+[last]:
        for r in scan(path):
            g=r['source_game_id']
            graph.add(g,r['board_family'])
            audit[g,r['ply']]=(r['stratum'],r['position_sha256'])
    groups={g:k for k,members in graph.components().items() for g in members}
    old=set()
    protect=set()
    for r in scan(MIX/'train.jsonl'):
        protect.add(r['board_family'])
        if r['training_domain']=='brainking':
            old.add(r['id'])
    assert len(old)==94970
    for ref in read(C12/'P3.done.json')['pools'].values():
        protect.update(r['family'] for r in read_jsonl(_binding(ROOT,ref)))
    protect.update(read(C12/'protocol/training-families.json'))
    dev_groups={groups[r['episode_id']] for r in scan(MIX/'dev.jsonl')}
    prior=set()
    excluded=Counter()
    counts=Counter()
    seen=set()
    def normal(r,kind):
        pos=Position.from_dict(r['position'])
        g=r['episode_id']
        typ,sha=audit[g,pos.ply]
        assert position_hash(pos)==sha and _family(pos)==r['board_family']
        assert len(r['target_wld'])==3 and abs(sum(r['target_wld'])-1)<1e-5 and min(r['target_wld'])>=0
        verify_observation(r)
        assert r['id'] not in seen
        seen.add(r['id'])
        counts[kind]+=1
        return dict(id=r['id'],game=g,group=groups[g],source=kind,family=r['board_family'],
                    stratum=typ,position=r['position'],target_wld=r['target_wld'])
    def merged():
        for r in scan(MIX/'dev.jsonl'):
            yield normal(r,'legacy')
        for r in scan(EXP/'train.jsonl'):
            g=r['episode_id']
            prior.add(groups[g])
            if groups[g] in dev_groups:
                excluded[g]+=1
                continue
            kind='old' if r['id'] in old else 'dec07'
            if kind=='dec07':
                assert r['board_family'] not in protect
            protect.add(r['board_family'])
            yield normal(r,kind)
        for r in scan(latest):
            p=r['provenance']
            g=p['source_game_id']
            assert r['role']=='unassigned' and r['teacher_spec']==mixed['teacher_spec']
            assert r['request']['visits']==64 and len(r['request']['moves'])==r['position']['ply']
            assert groups[g] not in dev_groups and p['family'] not in protect
            protect.add(p['family'])
            pos=Position.from_dict(r['position'])
            yield normal(dict(**observation(pos),id=p['candidate_id'],episode_id=g,position=r['position'],
                         board_family=p['family'],target_wld=r['teacher_wld']),p['selection'])
    file=D/'inventory.jsonl'
    write_rows(file,merged())
    assert counts==dict(legacy=5030,old=94888,dec07=49533,new_collection=51647,old_reserve=64330),counts
    assert sum(excluded.values())==82
    return dict(file=bound(ROOT,file),counts=counts,excluded=excluded,prior=sorted(prior))


def fair_order(ds,rng):
    bins=defaultdict(list)
    for r in ds:
        bins[r['group']].append(r)
    active=list(bins.values())
    for group in active:
        rng.shuffle(group)
    while active:
        rng.shuffle(active)
        for group in active:
            yield group.pop()
        active=[group for group in active if group]


def split():
    info=read(BASE/'sources.done.json')
    prior=set(info['prior'])
    source=_binding(ROOT,info['file'])
    groups=Counter(r['group'] for r in scan(source) if r['source']=='new_collection' and r['group'] not in prior)
    assert sum(groups.values())==49163
    ordered=sorted(groups,key=lambda g:hashlib.sha256(('C13-'+g).encode()).digest())
    reserve={}
    for role,goal in [('sealed',8000),('fresh',5000)]:
        count=0
        while count<goal:
            group=ordered.pop()
            reserve[group]=role
            count+=groups[group]
    _write(P/'reserved-groups.json',reserve)
    pool=defaultdict(list)
    families=set()
    seen=set()
    for r in scan(source):
        f=r['family']
        families.add(f)
        role='legacy' if r['source']=='legacy' else reserve.get(r['group'])
        if role:
            pool[role].append(r)
        elif f not in seen:
            seen.add(f)
            pool['O' if r['source']=='old' else 'N'].append(r)
    for key in ('sealed','fresh','legacy'):
        assert not seen.intersection(r['family'] for r in pool[key])
    assert len(pool['legacy'])==5030
    rng=random.Random(73413)
    for width in (50,1000):
        bins=defaultdict(lambda:[[],[]])
        for i,k in enumerate(('O','N')):
            for r in pool[k]:
                p=r['position']
                bins[p['ply']//width,r['stratum'],p['side']][i].append(r)
        total=sum(min(len(a),len(b)) for a,b in bins.values())
        if total>=65536:
            break
    size=65536 if total>=65536 else 32768
    assert total>=size
    pairs=[]
    for key,(a,b) in sorted(bins.items()):
        cap=min(len(a),len(b))
        pairs.append((key,cap,cap*size//total))
    extra=size-sum(n for k,c,n in pairs)
    pairs.sort(key=lambda item:-(item[1]*size%total))
    chosen={'O':[],'N':[]}
    strata={}
    for i,(key,cap,n) in enumerate(pairs):
        n+=int(i<extra)
        strata[str(key)]=n
        for letter,ds in zip(('O','N'),bins[key]):
            seq=fair_order(ds,rng)
            chosen[letter].extend(next(seq) for _ in range(n))
    pool.update(chosen)
    def materialize(ds):
        for i,r in enumerate(ds):
            if i%1024==0:
                guard()
            yield dict(**observation(Position.from_dict(r['position']),check_terminal=False),
                       id=r['id'],episode_id=r['game'],group_id=r['group'],weight=1.,
                       board_family=r['family'],stratum=r['stratum'],source=r['source'],
                       target_wld=r['target_wld'],position=r['position'])
    refs={}
    for k,ds in pool.items():
        progress(pool=k,rows=len(ds))
        if k in ('O','N'):
            assert len(ds)==len({r['family'] for r in ds})==size
        file=D/(k+'.jsonl')
        # The long-term reserve is recorded by ID only.
        if k=='sealed':
            write_rows(file,[dict(id=r['id'],group=r['group'],family=r['family']) for r in ds])
        else:
            write_rows(file,materialize(ds))
        refs[k]=bound(ROOT,file)
    _write(P/'families.json',sorted(families))
    return dict(files=refs,counts={k:len(v) for k,v in pool.items()},size=size,
                sources=Counter(r['source'] for r in pool['N']),width=width,quotas=strata,
                families=bound(ROOT,P/'families.json'))


def execute(stage,players):
    return sources() if stage=='sources' else split()
