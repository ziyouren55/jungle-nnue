"""C22 reduction from saved records, replay validation and compact export."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile

from . import c21 as c
from .c22 import OUT, V2, V3, PRIORITY, KEYS, read, f, require, sha, LIMITS
from .c22_policy import paired
from .c22_summary import summary

DOCS=f.ROOT/'docs/experiments/rl-c22'
DEST=OUT/'review'


def write(name,obj):
    (DEST/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def lines(name,rows):
    (DEST/name).write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows))


def sheet(name,rows):
    with (DEST/(name+'.csv')).open('w',newline='') as stream:
        w=csv.DictWriter(stream,list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,separators=(',',':')) if isinstance(v,(dict,list,tuple)) else v
                        for k,v in row.items()})


def zone(g,r):
    def near(s):
        den=c.DENS[s]
        return all(abs(m.target%7-den%7)+abs(m.target//7-den//7)<=r for m in g.moves[-4:])
    a,b=near(g.position.side),near(-g.position.side)
    return 'other' if a==b else 'own' if a else 'enemy'


def timing(g,n):
    side=g.positions[n].side
    first=None
    again=None
    capture=None
    streak=0
    for j in range(n,len(g.moves)):
        if g.moves[j]!=g.moves[j-4] and first is None:
            first=j
        if g.positions[j].board[g.moves[j].target] and capture is None:
            capture=j+1-n
        streak=streak+1 if g.positions[j+1].board==g.positions[j-3].board else 0
        if first is not None and again is None and streak>=20 and j-first>=20:
            again=j+1-n
    return dict(deviated=first is not None,by=g.positions[first].side*side if first is not None else None,
                after=first+1-n if first is not None else None,reentry=again,capture=capture)


def divergence(a,b):
    return next((j+1 for j,(x,y) in enumerate(zip(a,b)) if x!=y),None)


def compact(key,x):
    log=x['log']
    g=c.Game.replay(log)
    n=x['start']
    require(len(g.moves)==n+len(x['turns']) and log['result']['winner']*x['side']==x['result'],key)
    for j,t in enumerate(x['turns'],n):
        who='forced' if j==n and t['actor']=='forced' else ('H0' if g.positions[j].side==x['side'] else 'T100')
        require(t['actor']==who and g.moves[j].to_list()==t['move'],'actors')
        if who=='T100' and 'opponent' in x:
            z=LIMITS[x['opponent']]
            require(t['request_go']==f"go depth 24 movetime {z['movetime']} nodes {z['nodes']} noise 0 seed 1729",'limits')
    return dict(id=key,side=x['side'],result=x['result'],reason=log['result']['reason'],
                moves=[m.to_list() for m in g.moves])


def evidence(x,b,j):
    if not x.get('evidence'):
        return {}
    ev=x['evidence']
    actual=[a['move'] for a in b['turns']]
    g=c.prefix(b['log'],j)
    traces=[]
    for it in ev['iterations']:
        h=c.Game.replay(g.to_dict())
        pv=[x['move']]+it['pv']
        for m in pv:
            h.push(c.Move(*m))
        traces.append(dict(depth=it['depth']+1,pv=pv,actual=actual[:len(pv)],delta=divergence(pv,actual),
            leaf=h.position.to_dict(),raw_wld=read(OUT/'leaves.json')[c.position_hash(h.position)],value=-it['value'],nodes=it['nodes']))
    return dict(traces=traces,tt_hits=ev['tt_hits'],cuts=ev['beta_cutoffs'])


def old_tables(records):
    rows=[]
    traces={}
    counter=[]
    for path in sorted((OUT/'old').glob('*.json')):
        k=path.stem
        root,src,dst=k.split('-')
        x=read(path)
        orig=read(V2/'branches'/path.name)
        g=read(V2/'groups'/(root+'.json'))
        a=next(a for a in g['rows'] if a['id']==k)
        ref='original-'+k
        records[ref]=compact(ref,orig)
        actual=[z['move'] for z in orig['turns']]
        if root in PRIORITY:
            traces[k]=x
        for tier in ('M','M2'):
            name=f'{root}-{tier}-{src}-{dst}'
            p=OUT/'branches'/(name+'.json')
            if not p.exists():
                continue
            trial=read(p)
            records[name]=compact(name,trial)
            seq=[z['move'] for z in trial['turns']]
            delta=divergence(actual,seq)
            rows.append(dict(root=root,action=a['action'],labels=a['sources'],reference=ref,branch=name,
                tier=tier,ply=g['ply'],original=a['result'],result=trial['result'],different=actual!=seq,
                first=delta,oldmove=actual[delta-1] if delta else None,newmove=seq[delta-1] if delta else None,
                depth=x['deep']['completed_depth']+1,nodes=x['deep']['nodes'],
                stops=dict(Counter(t['stop_inferred'] for t in trial['turns'] if 'stop_inferred' in t))))
        for label in ('real','pv','d4-real','d4-pv','d8-real','d8-pv'):
            p=OUT/'counter'/(k+'-'+label+'.json')
            if p.exists():
                trial=read(p)
                records[p.stem]=compact(p.stem,trial)
                counter.append(dict(id=p.stem,action=a['action'],step=trial['offset']+1,
                                    forced=trial['response'],result=trial['result']))
    sheet('counter',counter)
    sheet('old',rows)
    write('old-pv.json',traces)
    write('regression.json',read(OUT/'regression.json'))
    for p in sorted((V3/'branches').glob('?-F06-*.json')):
        x=read(p)
        name='v3-'+p.stem
        records[name]=compact(name,x)
    sheet('v3',[{k:v for k,v in t.items() if k!='path'} for t in read(V3/'recheck.json')])
    return rows


def reduce():
    DEST.mkdir(exist_ok=True)
    book=read(OUT/'book.json')
    manifest=read(OUT/'manifest.json')
    require(read(OUT/'freeze.json')==dict(book=sha(book),manifest=sha(manifest)),'freeze')
    total=read(OUT/'main.json')['n']
    write('manifest.json',manifest)
    write('report-version.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=f.ROOT,text=True).strip(),
          files={p.name:f.sha256_file(p) for p in Path(__file__).parent.glob('review_c22*.py')}))
    write('freeze.json',read(OUT/'freeze.json'))
    write('initial.json',book['rows'][0]['log']['initial'])
    records={}
    old=old_tables(records)
    families,roots,ranks,choices,actions,ys,zones,costs,coverage,alternate=[],[],[],[],[],[],[],[],[],[]
    excluded=book['excluded']+[dict(id=r['id'],seed=r['seed'],reason='timing' if i<128 else 'holdout')
        for i,r in enumerate(book['rows']+book['holdout']) if i>=total]
    examples={}
    for row in book['rows'][:total]:
        k=row['id']
        nat=read(OUT/'games'/(k+'.json'))
        records[k]=compact(k,nat)
        ng=c.Game.replay(nat['log'])
        j=c.trigger(row,ng)
        families.append(dict(id=k,seed=row['seed'],side=row['side'],trigger=j,order=row['order'],
            opening=[t['move'] for t in row['log']['moves']],seconds=nat['elapsed']))
        if j is None:
            excluded.append(dict(id=k,seed=row['seed'],reason='not triggered'))
            continue
        d=read(OUT/'decisions'/(k+'.json'))
        g=c.Game.replay(d['prefix'])
        p=g.position
        r=d['rank']
        s=d['choice']
        m=s['moves']
        a,b=r['normal'],d['B']
        roots.append(dict(id=k,ply=j,nc=p.no_capture,R=r['R'],hash=r['hash'],side=p.side,board=list(p.board),
                          zone=zone(g,4),zone3=zone(g,3),O=ng.moves[j].to_list(),sameO=ng.moves[j].to_list()==m['A']))
        for label,nodes,ev,seconds in [('A',a['nodes'],a['evaluations'],a['seconds']),
                ('G',d['budget'],d['geval'],d['gseconds']),('B',b['nodes'],b['evaluations'],b['seconds'])]:
            costs.append(dict(id=k,policy=label,nodes=nodes,evals=ev,ms=1000*seconds,
                              static=d['static'] if label=='G' else 0,legal=len(r['rows'])))
        rr=[]
        for x in r['rows']:
            item={q:v for q,v in x.items() if q!='evidence'}
            item['nodes']=x.get('evidence',{}).get('nodes',0)
            rr.append(item)
        ranks.append(dict(id=k,ply=j,side=p.side,hash=r['hash'],prefix=records[k]['moves'][:j],
                         rows=rr,normal={q:a[q] for q in ('value','nodes','pv')},depth=r['depth'],
                         A=m['A'],B=m['B'],choice=s,budget=d['budget']))
        choices.append(dict(id=k,reason=s['reason'],flags=s['flags'],depth=r['depth'],**m))
        y=dict(id=k,depth=r['depth'],reason=s['reason'],changed=m['A']!=m['G'],zone=zone(g,4),zone3=zone(g,3))
        branches={}
        for tier in ('T100','M','M2'):
            for label,move in m.items():
                if not move:
                    continue
                name=f'{k}-{tier}-{move[0]}-{move[1]}'
                path=OUT/'branches'/(name+'.json')
                if not path.exists():
                    continue
                if name not in records:
                    x=read(path)
                    require(x['token']==sha([d['prefix'],move,LIMITS[tier],1729]) and
                            x['turns'][0]['actor']=='forced','key')
                    records[name]=compact(name,x)
                    zones.append(dict(id=name,root=k,tier=tier,zone=y['zone'],zone3=y['zone3'],
                        **timing(c.Game.replay(x['log']),j),end=records[name]['reason'],seconds=x['elapsed']))
                rec=records[name]
                actions.append(dict(root=k,label=label,tier=tier,id=name,move=move,result=rec['result']))
                if tier=='T100':
                    y[label]=rec['result']
                    branches[label]=name
                else:
                    alternate.append(dict(id=k,label=label,tier=tier,t100=y[label],fixed=rec['result'],
                        first=divergence(records[branches[label]]['moves'][j:],rec['moves'][j:])))
        ys.append(y)
        if (OUT/'done'/('top'+k+'.json')).exists():
            best=max(y['S'+str(i)] for i in range(1,4))
            extra=max(y['S4'],y['S5'])
            missed=[u for u in ('S1','S2','S3') if y[u]>max(y['A'],y['G'])]
            flags={tuple(v['move']):v['reason'] for v in s['flags']}
            coverage.append(dict(id=k,A=y['A'],G=y['G'],top3=best,extra=extra,
                only45=best<1 and extra==1,miss=missed,
                filters=[flags.get(tuple(m[u]),s['reason']) for u in missed],
                saved=[u for u in missed if any(v['id']==k and v['label']==u and v['fixed']>w['fixed']
                       for v in alternate for w in alternate if w['id']==k and w['label']=='A')]))
        if y['A']!=y['G']:
            change='better' if y['G']>y['A'] else 'worse'
            if change:
                examples[change+k]=dict(id=k,**{q:evidence(next(t for t in r['rows'] if t['move']==m[q]),
                    read(OUT/'branches'/(branches[q]+'.json')),j) for q in 'AG'})
    for z in coverage:
        fixed={x['label']:x['fixed'] for x in alternate if x['id']==z['id'] and x['tier']=='M2'}
        z['saved2']=[a for a in z['miss'] if a in fixed and fixed[a]>fixed['A']]
    stats=summary(ys,total,len(roots))
    write('summary.json',stats)
    write('examples.json',examples)
    lines('games.jsonl',records.values())
    lines('rankings.jsonl',ranks)
    for name,rows in [('families',families),('roots',roots),('excluded',excluded),('decisions',choices),
                      ('actions',actions),('outcomes',ys),('transitions',stats['transitions']),('zones',zones),
                      ('coverage',coverage),('costs',costs),('alternate',alternate)]:
        sheet(name,rows)
    slices=[]
    for label,part in [('changed',[x for x in ys if x['changed']]),('depth4',[x for x in ys if x['depth']>=4])]+[
        (z+'-'+s,[x for x in ys if x[z]==s]) for z in ('zone','zone3') for s in ('own','enemy','other')]:
        slices.append(dict(group=label,**paired(part,'A','G')))
    sheet('subsets',slices)
    budget=dict(pilot=read(OUT/'pilot.json'),main=read(OUT/'main.json'),clock=read(OUT/'clock.json'),
        generation=sum(x['seconds'] for x in families),continuations=sum(x['seconds'] for x in zones),
        old_seconds=read(OUT/'phase.json')['seconds'])
    for a in 'AGB':
        budget[a]={}
        for field in ('nodes','evals','ms'):
            vs=sorted(x[field] for x in costs if x['policy']==a)
            budget[a][field]=[statistics.median(vs),vs[math.ceil(len(vs)*.95)-1]] if vs else []
    budget['filter_counts']=dict(Counter(item['reason'] for row in choices for item in row['flags']))
    budget['failures']=len(list((OUT/'errors').glob('*.json')))
    budget['B_changes']=len([row for row in choices if row['A']!=row['B']])
    budget['extra_seconds']=read(OUT/'extra-clock.json')['seconds']
    write('extra2.json',read(OUT/'extra2.json'))
    write('budget.json',budget)
    sheet('risks',[dict(pair=a+b,source=u,target=v,roots=[x['id'] for x in ys if x.get(a)==u and x.get(b)==v])
                   for a,b in ['AG','AU','AB','BG'] for u in [1,0,-1] for v in [1,0,-1]])
    print(stats,budget)


def pack():
    src=Path(__file__).parent
    for mod in ['c22_policy','c22_summary','captures','engine/rules','engine/game']:
        p=DEST/'jungle_nnue'/(mod+'.py')
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy(src/(mod+'.py'),p)
        (p.parent/'__init__.py').write_text('')
    shutil.copy(src/'review_c22_verify.py',DEST/'verify.py')
    for mod in ('c22.py','c22_diagnose.py','review_c22.py','review_c22_extra.py','review_c22_m2.py'):
        shutil.copy(src/mod,DEST/mod)
    for name in ('plan.md','README.md','results.md'):
        if (DOCS/name).exists():
            shutil.copy(DOCS/name,DEST/name)
    (DEST/'changes.txt').write_bytes(subprocess.check_output(
        ['git','show','--stat','--oneline',read(OUT/'manifest.json')['revision']],cwd=f.ROOT))
    def checks():
        (DEST/'checksums.sha256').write_text(''.join(
            f.sha256_file(p)+'  '+str(p.relative_to(DEST))+'\n' for p in sorted(DEST.rglob('*'))
            if p.is_file() and p.name!='checksums.sha256'))
    checks()
    result=json.loads(subprocess.check_output([sys.executable,'-B','verify.py'],cwd=DEST))
    print(result)
    write('audit.json',dict(**result,passed=True,local='Game.replay, actors, budget commands, tokens, prefix and outcome'))
    checks()
    path=OUT/'C22-review-compact-20261220.zip'
    tmp=path.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(DEST.rglob('*')):
            if p.is_file():
                z.write(p,p.relative_to(DEST))
    with tempfile.TemporaryDirectory(dir=OUT) as d, zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None,'CRC')
        z.extractall(d)
        again=json.loads(subprocess.check_output([sys.executable,'-B','-I','-c',
            'import sys,runpy;sys.path.insert(0,".");runpy.run_path("verify.py",run_name="__main__")'],cwd=d))
        require(result==again,'audit')
    tmp.replace(path)
    meta=dict(name=path.name,size=path.stat().st_size,sha256=f.sha256_file(path))
    (OUT/'archive.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)


if __name__=='__main__':
    if sys.argv[1:]==['reduce']:
        reduce()
    elif sys.argv[1:]==['pack']:
        pack()
    else:
        raise SystemExit('reduce | pack')
