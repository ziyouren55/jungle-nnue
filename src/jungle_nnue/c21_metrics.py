"""Standalone tabulation from C21 per-root JSON; requires only Python 3."""
import json
from pathlib import Path
from collections import Counter,defaultdict
import random


def read(p):
    return json.loads(p.read_text())


def tally(d):
    arm={r['id']:r.get('cohort') for r in read(d/'book.json')['rows']}
    out=[]
    for path in sorted((d/'groups').glob('*.json')):
        g=read(path)
        key=g['id']
        r=read(d/'ranks'/(key+'.json'))
        t=read(d/'teachers'/(key+'.json'))['choice']['move']
        moves={a:x['move'] for x in g['rows'] for a in x['sources']}
        assert moves['A']==r['A'] and moves['T']==t
        assert len({tuple(x['move']) for x in g['rows']})==len(g['rows'])
        if 'U' in moves:
            assert moves['U']==next(x['move'] for x in r['rows'] if x['move']!=r['A'])
        y={a:x['result'] for x in g['rows'] for a in x['sources']}
        stage='follow' if 'p' in key else ('main' if int(key[1:])<24 else 'defense')
        if arm[g['family']]:
            stage='main' if arm[g['family']]=='loop' else 'control'
        if g['repeat']:
            stage='repeat'
        def rank(m):
            return 1+next(j for j,x in enumerate(r['rows']) if x['move']==m) if r['depth'] else None
        out.append(dict(id=key,family=g['family'],stage=stage,ply=g['ply'],depth=r['depth'],tie=g['tie'],
            n=len(g['rows']),legal=len(r['rows']),A_rank=rank(moves['A']),T_rank=rank(t),
            distinct=len(set(tuple(moves[a]) for a in ('A','T','U') if a in moves))==3,
            same=t==moves['A'],**y))
    groups=[x for x in out if x['stage']=='main']
    primary=[x for x in groups if x['depth']>=4 and 'U' in x]
    ydraw=[x for x in primary if x['A']==0 and 'S3' in x]
    def benefit(x):
        return any(x[a]==1 for a in ('S1','S2','S3'))
    cross=Counter(('both' if benefit(x) else 'teacher') if x['T']==1 else
                  ('student' if benefit(x) else 'neither') for x in ydraw)
    def score(xs,a):
        return [sum(x.get(a)==v for x in xs) for v in (1,0,-1)]
    def metrics(xs):
        return dict(n=len(xs),**{a:score(xs,a) for a in ('A','U','T','S1','S2','S3')})
    control=[x for x in out if x['stage']=='control' and x['depth']>=4 and 'U' in x]
    tables=[]
    for label,xs in [('primary',primary),('distinct',[x for x in primary if x['distinct']]),
                     ('no_tie',[x for x in primary if not x['tie']]),
                     ('shallow',[x for x in groups if x['depth']==2 and 'U' in x]),
                     ('A_first',[x for x in primary if x['A_rank']==1]),
                     ('A_other',[x for x in primary if x['A_rank']!=1]),
                     *([('control',control)] if any(arm.values()) else []),
                     ('defense',[x for x in out if x['stage']=='defense']),
                     ('follow',[x for x in out if x['stage']=='follow'])]:
        for a,b in ['AU','AT','TU']:
            pairs=[(x[a],x[b]) for x in xs if a in x and b in x]
            deltas=[(v-u)/2 for u,v in pairs]
            ci=None
            if len(pairs)>=8 and label!='follow':
                rng=random.Random(20261220)
                vals=sorted(sum(rng.choices(deltas,k=len(pairs)))/len(pairs) for _ in range(10000))
                ci=[vals[249],vals[9749]]
            tables.append(dict(group=label,change=a+b,n=len(pairs),delta=sum(deltas),
                mean=sum(deltas)/len(pairs) if pairs else None,ci=ci,
                **{x+y:pairs.count((i,j)) for i,x in zip([1,0,-1],'WDL') for j,y in zip([1,0,-1],'WDL')}))
    follow=[x for x in out if x['stage']=='follow']
    stats=dict(trigger=len(groups),primary=metrics(primary),draw=metrics(ydraw),cross=dict(cross),
        onlythird=sum(x['S3']==1 and 1 not in [x['S1'],x['S2']] for x in ydraw),
        Aoutside=sum(x['A_rank']>3 for x in primary),depth=dict(Counter(str(x['depth']) for x in groups)),
        no_tie=metrics([x for x in primary if not x['tie']]),
        shallow=metrics([x for x in groups if x['depth']==2]),defense=metrics([x for x in out if x['stage']=='defense']),
        follow=metrics(follow),improved=sorted({x['family'] for x in follow if x['T']>x['A']}),
        worsened=sorted({x['family'] for x in follow if x['T']<x['A']}))
    if any(arm.values()):
        stats.update(control=metrics(control),control_trigger=sum(x['stage']=='control' for x in out),
                     all_A_draw=metrics([x for x in primary if x['A']==0]))
    return out,tables,stats


if __name__=='__main__':
    import sys
    print(json.dumps(tally(Path(sys.argv[1]))[-1],indent=2))
