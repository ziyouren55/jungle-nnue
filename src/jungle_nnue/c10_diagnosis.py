"""Separate diagnostics. No teacher values are consumed by training or selection."""
import time,os,random,traceback,csv
from collections import Counter,defaultdict
from .c10_history import ROOT,BASE,C9,A,read,read_jsonl,_write,write_rows,evaluators,replay,CFG,CONFIG,committed_config
from .c9_diagnosis import query,features
from .c6_tactics import prove_tactic
from .engine.verification import digest,independent_outcome,independent_play
from .engine.teacher_v2 import label
from .data.teacher_session import TeacherSession
from .engine.teacher_cuda import assets

D=BASE/'diagnosis'

def source(row):
    ref=row['sources'][0]
    log=read(ROOT/ref['path'])['log']
    assert replay(log)[ref['index']]==row['state']
    return log['initial'],[x['move'] for x in log['moves'][:ref['index']]]

def old_cases():
    pairs=read(C9/'diagnosis/pairs.json')['scores_x2']
    rows=[read(p) for p in sorted((C9/'diagnosis/search').glob('*.json'))]
    probes=[r for r in rows if r['grade']=='A'][:8]
    bins=defaultdict(list)
    for r in rows:
        pair=pairs[r['key']]
        d=pair['MC4-64']-pair['H0']
        changed=r['960']['H0']['move']!=r['960']['MC4-64']['move']
        key='control' if not changed else 'gain' if d>0 else 'loss' if d<0 else 'same'
        bins[key].append(r)
    selected=[]
    for k,n in [('gain',14),('loss',14),('same',8),('control',6)]:
        for r in bins[k][:n]:
            selected.append(dict(state=r['state'],sources=r['sources'],proof=r['proof'],key=r['key'],outcome_stratum=k))
    return probes,selected

def new_cases():
    records=defaultdict(dict)
    for r in csv.DictReader((A/'games.csv').open()):
        if r['matchup'].endswith('/Misty-D4'):
            records[r['opening_seed']+'-'+r['left_model_color']][r['matchup'].split('/')[0]]=r
    selected=[]
    used=set()
    for name in ('Low-MC','W-MC'):
        for sign in (-1,1):
            count=0
            for k,group in sorted(records.items()):
                if sign*(float(group[name]['score'])-float(group['H0']['score']))<=0:continue
                a,b=[read(ROOT/group[x]['game_path'])['log'] for x in ('H0',name)]
                idx=next((i for i,(x,y) in enumerate(zip(a['moves'],b['moves'])) if x!=y),None)
                if idx is None or idx<16 or idx%2!=int(k.endswith('white')):continue
                s=replay(a)[idx]
                if digest(s) in used:continue
                used.add(digest(s))
                try:proof=prove_tactic(s,time.perf_counter()+1)
                except ValueError as e:
                    if 'time budget' not in str(e):raise
                    proof=None
                selected.append(dict(state=s,sources=[dict(name=x,path=group[x]['game_path'],index=idx) for x in ('H0',name)],
                    key=k,proof=proof,outcome_stratum=name+str(sign)))
                count+=1
                if count>=3:break
    return selected

def ask(teacher,r,id,budget,move=None):
    initial,moves=source(r)
    if move is not None:moves.append(move)
    req=dict(initial=initial,moves=moves,id=id,visits=budget,mode='root')
    res=teacher.ask(req,independent=True)
    w=label(res)
    return dict(wld=w,q=(w[0]-w[1])*(1 if move is None else -1),visits=budget)

def diagnose(which):
    d=D/which
    d.mkdir(parents=True,exist_ok=True)
    probes,selected=old_cases()
    if which=='history':selected=new_cases()
    players=read(A/'model_bindings.json')['players']
    roster={n:players[n] for n in ('H0','Low-MC','W-MC')}
    roster['MC4-64']=read(C9/'diagnosis/players.json')['MC4-64']
    models=evaluators(ROOT,roster)
    write_rows(d/'selected_positions.jsonl',selected)
    for i,r in enumerate(selected):
        s=r['state']
        r['flags']=features(s)
        r['search']={str(n):query(models,s,n) for n in (960,3072,6144)}
        r['grade']='A' if r['proof'] else 'U'
        if i%5==0:print('cross search',which,i,len(selected),flush=True)
    cfg=read(ROOT/'configs/experiments/teacher-cuda-dev-v1.json')
    folder=D/'teacher_reference'/which
    try:
        manifest,_=assets(ROOT,cfg)
        with TeacherSession(ROOT,cfg,folder,time.perf_counter()+600) as teacher:
            assert len(probes)==8
            checks=[ask(teacher,r,'test-'+str(i),32) for i,r in enumerate(probes)]
            _write(d/'compatibility.json',dict(manifest=manifest,checks=checks,precision='fp32'))
            for i,r in enumerate(selected):
                if r['proof']:continue
                choices=[]
                for level in ('960','3072','6144'):
                    for v in r['search'][level].values():
                        if v['move'] not in choices:choices.append(v['move'])
                if len(choices)<2:continue
                refs=[]
                for j,m in enumerate(choices[:4]):
                    outcome=independent_outcome(independent_play(r['state'],m))
                    if outcome:
                        scores=[dict(q=outcome['winner']*r['state']['side'],rule=outcome)]*2
                    else:
                        scores=[ask(teacher,r,f'case-{i}-{j}-{n}',n,m) for n in (32,64)]
                    refs.append(dict(move=m,scores=scores))
                r['candidate_reference']=refs
                ranked=[sorted([(x['scores'][j]['q'],x['move']) for x in refs],reverse=True) for j in (0,1)]
                if ranked[0][0][1]==ranked[1][0][1] and all(a[0][0]-a[1][0]>=.1 for a in ranked):
                    r.update(grade='B',preferred=ranked[0][0][1])
    except Exception:
        _write(d/'teacher_error.json',dict(error=traceback.format_exc()))
    for r in selected:
        accepted=r['proof']['acceptable'] if r['grade']=='A' else [r.get('preferred')]
        r['supported']={n:(v['move'] in accepted if r['grade']=='A' or r['grade']=='B' and
            v['move'] in [x['move'] for x in r['candidate_reference']] else None) for n,v in r['search']['960'].items()}
    write_rows(d/'search.jsonl',selected)
    _write(d/'result.json',dict(counts=Counter(r['grade'] for r in selected),states=len(selected)))
    print('diagnostics',which,read(d/'result.json'),flush=True)

if __name__=='__main__':
    committed_config(ROOT,CONFIG)
    os.sched_setaffinity(0,{20,22})
    diagnose('old')
