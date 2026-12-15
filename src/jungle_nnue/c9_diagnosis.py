"""C9 reproducible paired replay and cross-budget diagnostics."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv,random,time,os
from .c3_rollouts import bound, evaluators, read, search_target, search_turn, write_rows, rules_families
from .c3_training import read_jsonl
from .c5_collection import run_receipt
from .c6_tactics import prove_tactic
from .c7_labels import child_search
from .c7_pipeline import tactics
from .data.supervision_study import committed_config
from .engine.context import observation
from .engine.rules import Position
from .engine.verification import replay, digest, independent_moves, independent_play
from .restart_matches import _binding, _family, _write

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/experiments/rl-c9/v1.json'
CFG=read(CONFIG)
BASE=ROOT/CFG['output']
OLD=ROOT/CFG['old']
D=BASE/'diagnosis'
M='MC4-64'
S='S-C8-64'

def features(s):
    moves=independent_moves(s)
    b=s['board']
    side=s['side']
    return dict(ply=s['ply'],no_capture=s['no_capture'],side=side,legal=len(moves),
                material=sum((v>0)-(v<0) for v in b)*side,pieces=sum(bool(v) for v in b),
                captures=sum(bool(b[j]) for i,j in moves),den=any(j==(3 if side==1 else 59) for i,j in moves),
                jumps=sum(abs(i-j)>7 or abs(i-j) in (3,4) for i,j in moves),
                draw_remaining=min(400-s['ply'],200-s['no_capture']))

def cases():
    rng=random.Random(1729)
    groups=defaultdict(dict)
    natural=[]
    protected=set()
    for r in csv.DictReader((OLD/'evaluation/confirmation/games.csv').open()):
        log=read(_binding(ROOT,dict(path=r['game_path'],sha256=r['sha256'])))['log']
        states=replay(log)
        protected.update(rules_families(states))
        assert log['result']['winner']==int(r['winner'])
        for i in range(16,len(states)-1,max(1,(len(states)-17+7)//8)):
            natural.append(dict(path=r['game_path'],hash=digest(states[i]),**features(states[i])))
        if not r['matchup'].endswith('/Misty-D4'):
            continue
        k=r['opening_seed']+'-'+r['left_model_color']
        name=r['matchup'].split('/')[0]
        assert name not in groups[k]
        groups[k][name]=(int(2*float(r['score'])),log,r['game_path'])
    write_rows(D/'natural.jsonl',natural)
    _write(D/'match-families.json',sorted(protected))
    cells=defaultdict(list)
    joined={}
    assert len(groups)==96
    for k,g in groups.items():
        assert len(g)==3 and all(v[1]['moves'][:16]==g[M][1]['moves'][:16] for v in g.values())
        joined[k]={n:v[0] for n,v in g.items()}
        cells[g['H0'][0],g[M][0]].append(k)
    tables={n:[[sum(j[n]==i and j[M]==l for j in joined.values()) for l in range(3)] for i in range(3)] for n in ('H0',S)}
    _write(D/'pairs.json',dict(tables=tables,scores_x2=joined))
    print('paired',tables,flush=True)
    selected=[]
    for cell,keys in sorted(cells.items()):
        selected+=rng.sample(keys,len(keys) if abs(cell[0]-cell[1])==2 else min(5,len(keys)))
    out={}
    for k in selected:
        g=groups[k]
        start=16+int(k.endswith('white'))
        end=min(len(v[1]['moves']) for v in g.values())
        first=next((i for i in range(16,end) if len({tuple(v[1]['moves'][i]['move']) for v in g.values()})>1),None)
        for name,(_,log,path) in g.items():
            states=replay(log)
            ids=list(range(start,len(states)-1,2))
            if not ids: continue
            points=[(ids[-1],'late'),(rng.choice(ids),'random')]
            if first is not None and first in ids:points.insert(0,(first,'divergence'))
            for i,why in points:
                s=states[i]
                row=out.setdefault(digest(s),dict(key=k,state=s,flags=features(s),sources=[]))
                row['sources'].append(dict(name=name,path=path,index=i,why=why,move=log['moves'][i]['move']))
    items=list(out.values())
    rng.shuffle(items)
    items.sort(key=lambda x:x['sources'][0]['why']!='divergence')
    assert len(items)>=64
    write_rows(D/'cases.jsonl',items[:160])
    return items[:160]

def query(models,s,nodes):
    fast,portable=models
    results={}
    for name,model in fast.items():
        if nodes>960 and name=='MC4-128':continue
        p=Position.from_dict(s)
        dec=search_turn(p,model,nodes,30,None)
        q,kind,error=search_target(s,dec,portable[name])
        results[name]={a:dec[a] for a in ('move','nodes','pv','value','completed_depth','seconds')}
        results[name].update(q=q,kind=kind,static=portable[name].predict(observation(p)),error=error)
    return results

def lane(job):
    cpu,players,rows,deep=job
    os.sched_setaffinity(0,{cpu})
    models=evaluators(ROOT,players)
    for row in rows:
        s=row['state']
        path=D/'search'/(digest(s)+'.json')
        if path.exists():
            row=read(path)
        if '960' not in row:
            row['960']=query(models,s,960)
            try:
                row['proof']=prove_tactic(s,time.perf_counter()+1.5)
            except ValueError as e:
                if 'time budget' not in str(e):raise
                row['proof']=None
                row['timeout']=True
            row['grade']='A' if row['proof'] else 'U'
        if deep and 'references' not in row:
            for budget in (3072,6144):
                row[str(budget)]=query(models,s,budget)
            moves={tuple(x['move']) for key in ('960','3072','6144') for x in row[key].values()}
            moves.update(tuple(x['move']) for x in row['sources'])
            refs=[]
            for m in sorted(moves):
                child=independent_play(s,m)
                refs.append(dict(move=m,scores=[child_search(s,child,models[0]['H0'],models[1]['H0'],n,time.time()+35) for n in (6144,12288)]))
            row['references']=refs
            if not row['proof'] and len(moves)>1 and all('q' in a for r in refs for a in r['scores']):
                orders=[sorted([(r['scores'][j]['q'],r['move']) for r in refs],reverse=True) for j in (0,1)]
                if orders[0][0][1]==orders[1][0][1] and all(o[0][0]-o[1][0]>=.1 for o in orders):
                    row.update(grade='C',preferred=orders[0][0][1])
        _write(path,row)

def correct(row,m):
    if row['grade']=='A':return m in row['proof']['acceptable']
    if row['grade']=='C':return m==row['preferred']
    return None

def main():
    cfg=committed_config(ROOT,CONFIG)
    run=run_receipt(ROOT,BASE,cfg,CONFIG)
    (D/'search').mkdir(parents=True,exist_ok=True)
    print('C9 audit',run,flush=True)
    old=read(OLD/'protocol/inputs.json')
    _binding(ROOT,old['native'])
    players={'H0':old['model'],**{n:r for n,r in read(OLD/'training/main/result.json')['players'].items() if n in (M,S,'MC4-128')}}
    assert len(players)==4
    _write(D/'players.json',players)
    rows=cases()
    cpus=cfg['workers']
    for deep in (False,True):
        print('diagnosing',len(rows),'deep',deep,flush=True)
        with ProcessPoolExecutor(len(cpus)) as pool:
            list(pool.map(lane,[(cpu,players,rows[i::len(cpus)],deep) for i,cpu in enumerate(cpus)]))
        allrows=[read(p) for p in sorted((D/'search').glob('*.json'))]
        diff=lambda r:len({tuple(x['move']) for x in r['960'].values()})>1
        rows=[r for r in allrows if diff(r)][:64]+[r for r in allrows if not diff(r)][:32]
    counts=Counter()
    for r in allrows:
        grade=r['grade']
        counts[grade]+=1
        if grade=='U':continue
        h,m=[correct(r,r['960'][n]['move']) for n in ('H0',M)]
        counts[grade+'-'+('shared_correct' if h and m else 'shared_error' if not h and not m else 'gain' if m else 'regress')]+=1
        if '6144' in r and not m:
            counts[grade+('-rescue' if correct(r,r['6144'][M]['move']) else '-persistent')]+=1
    print('diagnosis',counts,flush=True)
    guard=tactics(ROOT,D,cfg,read(_binding(ROOT,cfg['c6_config'])),players)
    assert guard['guards']['H0']
    _write(D/'result.json',dict(counts=counts,guards=guard,finished=time.time()))
    print('audit complete',flush=True)

if __name__=='__main__':main()
