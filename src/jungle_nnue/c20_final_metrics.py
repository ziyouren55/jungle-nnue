"""Final C20 analysis. Distinct openings, not repeated continuations, are the blocks."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def analyze(folder):
    def table(name):
        with (folder/(name+'.csv')).open() as stream:
            return list(csv.DictReader(stream))

    roots=table('roots')
    raw=table('branches')
    results={(x['game_id'],x['arm']):int(x['result']) for x in raw if x['result']}
    treatment=table('second')
    second={(r['game_id'],r['arm'],r['rep']):int(r['result']) for r in treatment}
    assert len(second)==64
    scores=[]
    evidence=[]
    for r in roots:
        gid=r['game_id']
        group='fixed' if r['label']=='fixed' else 'system'
        p=json.loads((folder/'probes'/(gid+'.json')).read_text())
        z=dict(id=gid,family=r['family'],label=r['label'],group=group,tier=r['tier'],O=int(r['result']))
        for a in 'ABCD':
            z[a]=results[gid,a]
        z['second']=None
        if group=='system' and r['tier']=='T100':
            for a in 'CD':
                assert second[gid,a,'0']==second[gid,a,'1']
            assert second[gid,'C','0']==z['C']
            z['second']=second[gid,'D','0']
        scores.append(z)
        layers=[set(t['layers']) for t in p['compared'] if 'terminal' not in t]
        common=max(set.intersection(*layers),default=None) if layers else None
        def value(x):
            return x['score']*10000 if 'terminal' in x else x['layers'][common]
        q=next(t for t in p['compared'] if t['move']==p['T']['move'])
        evidence.append(dict(id=gid,group=group,tier=r['tier'],A=p['A']['move'],B=p['B']['move'],
             T=p['T']['move'],AeqT=p['A']['move']==p['T']['move'],BeqT=p['B']['move']==p['T']['move'],
             OeqA=p['O']['move']==p['A']['move'],depth=common,compared=len(p['compared']),
             teacher_rank=1+sum(value(x)>value(q) for x in p['compared']) if common else None,
             first_student=p['A']['completed_depth'],deeper_student=p['B']['completed_depth']))
    groups=[]
    intervals=[]
    family_rows=[]
    for group in ('fixed','system'):
        for tier in ('T100','D10','M5','all'):
            g=[z for z in scores if z['group']==group and tier in ('all',z['tier'])]
            if not g:
                continue
            labels='OABCD'
            if group=='system' and tier=='T100':
                labels+='E'
            def val(x,a):
                return x['second' if a=='E' else a]
            for a in labels:
                wins,draws,losses=[sum(val(z,a)==v for z in g) for v in (1,0,-1)]
                groups.append(dict(group=group,tier=tier,arm=a,n=len(g),families=len({z['family'] for z in g}),
                             wins=wins,draws=draws,losses=losses,win_rate=wins/len(g),loss_rate=losses/len(g),
                             draw_rate=draws/len(g),score=(wins+.5*draws)/len(g)))
            if tier=='all':
                continue
            for pair in ['AB','AC','CD','AD']+(['CE','ED'] if 'E' in labels else []):
                blocks=defaultdict(list)
                for z in g:
                    x,y=[val(z,a) for a in pair]
                    blocks[z['family']].append((int(y==1)-int(x==1),(y-x)/2))
                for k,b in blocks.items():
                    family_rows.append(dict(group=group,tier=tier,pair=pair,family=k,n=len(b),
                       delta_wins=sum(x for x,y in b),delta_points=sum(y for x,y in b)))
                if len(blocks)<8:
                    continue
                rng=random.Random(20261219)
                vals=list(blocks.values())
                sample=[]
                for _ in range(10000):
                    rows=[z for b in rng.choices(vals,k=len(vals)) for z in b]
                    sample.append(tuple(sum(r[i] for r in rows)/len(rows) for i in (0,1)))
                for i,name in enumerate(['win','score']):
                    v=sorted(r[i] for r in sample)
                    intervals.append(dict(group=group,tier=tier,pair=pair,metric=name,low=v[249],high=v[9749]))
    return dict(family_changes=family_rows,intervals=intervals,root_evidence=evidence,group_scores=groups,contrast=scores)


if __name__=='__main__':
    import sys
    print(json.dumps(analyze(Path(sys.argv[1])),ensure_ascii=False,indent=2))
