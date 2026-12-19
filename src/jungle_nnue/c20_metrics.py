"""Recomputable C20 tables, from plain CSV and compact replay logs."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path


def load(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def ids(rows):
    return {r['game_id'] for r in rows}


def outcomes(values):
    return '/'.join(str(values.count(v)) for v in (1,0,-1))


def calculate(folder):
    games,cycles,contacts,traps,pressure,defense,proof,branches=[load(folder,n) for n in
        'games cycles contacts traps pressure defense proof branches'.split()]
    byid={g['game_id']:g for g in games}
    assert len(byid)==len(games)==448
    expected={'D10':'0/17/111','T100':'95/67/94','M5':'10/46/8'}
    stats=[]
    for t in expected:
        allgames=[g for g in games if g['tier']==t]
        assert outcomes([int(g['result']) for g in allgames])==expected[t]
        for n in (32,16,8):
            if n>len(allgames)//8:
                continue
            for model in ['all','H0','M1','B1745','B1746']:
                gs=[g for g in allgames if int(g['family'])<n and model in ('all',g['model'])]
                group=ids(gs)
                for attack in ('-1','1'):
                    c=[r for r in contacts if r['game_id'] in group and r['attack']==attack]
                    ev=[r for r in traps if r['game_id'] in group and r['attack']==attack]
                    assert ids(ev)<=ids(c)
                    def agg(tag,items):
                        won=sum(byid[k]['result']==attack for k in ids(items))
                        return {tag:len(items),tag+'_games':len(ids(items)),tag+'_won':won,
                                **{tag+'_den'+str(d):sum(r['den'+str(d)]=='True' for r in items) for d in (4,8,16)}}
                    x=dict(tier=t,families=n,model=model,attack=attack,games=len(gs),
                           wdl=outcomes([int(g['result']) for g in gs]),contacts=len(c),contact_games=len(ids(c)),
                           ours=sum(float(g['ours']) for g in gs),opponent=sum(float(g['opp']) for g in gs),
                           cycles100=100*sum(int(g['cycles']) for g in gs)/sum(int(g['n'])-16 for g in gs))
                    for d in (20,40,80):
                        x['loop'+str(d)]=sum(int(g['longest'])>=d for g in gs)
                    x.update(agg('entries',ev))
                    for tag in ('same','switch'):
                        x.update(agg(tag,[r for r in ev if r['follow']==tag]))
                    x.update(agg('first',[r for r in ev if r['first']=='True']))
                    for j in range(3):
                        x.update(agg('g'+str(j),[r for r in ev if min(2,int(r['guards']))==j]))
                    stats.append(x)
    firsts=[]
    for r in traps:
        if r['tier']!='D10' and r['guards']=='1' and r['attack']=='-1' and r['to_end']=='4' and r['den4']=='True' and byid[r['game_id']]['cycles']!='0' and r['follow']!='none':
            firsts.append((r['game_id'],r['follow']))
    assert Counter(v for _,v in firsts)=={'same':5,'switch':5}
    signals=[]
    for t in expected:
        for side in ('-1','1'):
            for possible in (0,1):
                a=[r for r in pressure if r['game_id'].startswith(t+'-') and r['attack']==side
                   and r['guards']=='1' and ('True' in (r['same'],r['switch']))==possible]
                used=[r for r in a if r['played']=='True']
                signals.append(dict(tier=t,side=side,possible=possible,candidates=len(a),played=len(used),
                                    games=len(ids(used)),converted=sum(r['den4']=='True' for r in used),
                                    exceptions=sorted(ids([r for r in used if (r['den4']=='True')!=possible]))))
    pairs={}
    for r in branches:
        key=r['game_id'],r['arm']
        assert key not in pairs
        pairs[key]=r
    changes=[]
    for subset in ['fixed','system','T100','D10','M5']:
        for left,right in ('OA','AB','AC','CD','AD'):
            counts=Counter()
            families=set()
            for gid in sorted(ids(branches)):
                if (gid,right) not in pairs or (left!='O' and (gid,left) not in pairs):
                    continue
                y=pairs[gid,right]
                if subset not in (y['tier'],'fixed' if y['label']=='fixed' else 'system'):
                    continue
                x=byid[gid]['result'] if left=='O' else pairs[gid,left]['result']
                if not x or not y['result']:
                    continue
                counts[int(x),int(y['result'])]+=1
                families.add(byid[gid]['family'])
            changes.append(dict(group=subset,pair=left+right,n=sum(counts.values()),families=len(families),
                                **{a+b:counts[i,j] for a,i in zip('WDL',[1,0,-1]) for b,j in zip('WDL',[1,0,-1])}))
    return dict(attack=stats,signals=signals,changes=changes,
                totals=dict(games=len(games),cycles=len(cycles),entries=len(traps),defense=len(defense),
                            proof=len(proof),branches=len(branches),unknown=sum(r['whole']=='-1' for r in proof),
                            windows=sum(bool(r['alternative']) for r in proof),appendix=sorted(firsts)))


if __name__=='__main__':
    import sys
    print(json.dumps(calculate(Path(sys.argv[1])),ensure_ascii=False,indent=2))
