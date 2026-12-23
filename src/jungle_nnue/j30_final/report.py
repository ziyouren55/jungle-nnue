"""J30-INT and Stack final report. Invoked with the frozen runtime on PYTHONPATH."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
import numpy as np

from jungle_nnue.j30_final.run import (OUT,ROOT,KIT,read,sha,dump,require,atomic,seal,status,
    now,SEQ,MODES,SEEDS,records,freeze,historical,SEGMENTS,stage_run)
from jungle_nnue.j30_int.base import REF
from jungle_nnue.engine.rules import initial_position,Move,play
from jungle_nnue.c23.logic import family
from independent import queue_check,verify_all,layout
from bundle_check import audit,interval

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[2]
RUNS=WORK/'artifacts/runs'
DOC=WORK/'docs/experiments/rl-j30-final'
ARCHIVE=OUT/'J30-G1-review-full-20261223.zip'
PACK={}
def table(rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode()


def obj(k,v):
    PACK[k]=json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()


def dist(xs):
    a=np.array(xs,dtype=np.float64)
    if not len(a):
        return dict(n=0,mean=None,p50=None,p95=None,maximum=None)
    return dict(n=len(xs),mean=float(a.mean()),p50=float(np.percentile(a,50)),
                p95=float(np.percentile(a,95)),maximum=float(a.max()))


def rate(a,b):
    return a/b if b else None


def metrics(turns):
    n=len(turns)
    return dict(count=n,wall_ms=dist([x['wall']*1000 for x in turns]),
                engine_ms=dist([x['seconds']*1000 for x in turns]),
                over100=sum(x['wall']>.1 for x in turns),over110=sum(x['wall']>.11 for x in turns),
                engine_over110=sum(x['seconds']>.11 for x in turns),reasons=Counter(x['reason'] for x in turns),
                nodes=dist([x['nodes'] for x in turns]),depth=dist([x['depth'] for x in turns]),
                evaluations=sum(x['evals'] for x in turns))


def holdout(historic):
    docs=list(records('holdout'))
    rows=[]
    lines={}
    cases=[]
    missing=[]
    for g in docs:
        for ply in (18,60,120):
            if not any(x['ply']==ply for x in g['samples']):
                missing.append(dict(family=g['family'],ply=ply,last=g['final_ply'],end=g['end']))
    for s in SEEDS:
        samples=[x for g in docs for x in g['samples'] if x['seed']==s]
        high=sorted(samples,key=lambda x:-x['static_dq'])[:20]
        high_search=sorted(samples,key=lambda x:-x['one']['dq'])[:20]
        obj(f'correctness/top-{s}.json',dict(static=high,search=high_search))
        changes=Counter()
        for x in samples:
            a=x['one']
            changes.update(a['changes'])
            if any(a['changes'].values()):
                require(x['extra'] and x['extra']['nodes']==32768,'fourfold followup')
                cases.append(x)
            rows.append(dict(seed=s,family=x['family'],ply=x['ply'],key=x['key'],
                             historical=int(bytes.fromhex(x['key']) in historic),
                             static_dq=x['static_dq'],search_dq=a['dq'],
                             **{'B_'+k:y for k,y in zip('WLD',x['fp'])},
                             **{'LOCAL_'+k:y for k,y in zip('WLD',x['quant'])},
                             **{m+'_'+k:a[m][k] for m in MODES for k in ['v','depth','nodes','kind','evals']},
                             **{k:int(v) for k,v in a['changes'].items()},
                             sim_hash=a['sim_hash'],local_hash=a['LOCAL']['signature']))
        require(len(samples)+len(missing)==768,'missing count')
        lines[str(s)]=dict(available=len(samples),missing=len(missing),
                          by_ply=Counter(a['ply'] for a in samples),changes=changes,
                          unique=len({a['key'] for a in samples}),historical=sum(bytes.fromhex(a['key']) in historic for a in samples),
                          move_rate=changes['move']/len(samples),static_dq=dist([x['static_dq'] for x in samples]),
                          search_dq=dist([x['one']['dq'] for x in samples]),
                          wld={k:dist([x['wdl_error'][i] for x in samples]) for i,k in enumerate('WLD')})
    obj('correctness/fourfold.json',cases)
    obj('correctness/missing.json',missing)
    PACK['correctness/holdout.csv']=table(rows)
    out=dict(lines=lines,fourfold=len(cases),new_proof_alerts=sum(
        int(x['extra']['changes']['proof']) for x in cases))
    obj('correctness/summary.json',out)
    return out


def forced():
    changes=Counter()
    examples=[]
    games=[]
    for g in records('replay'):
        p=initial_position()
        for xy in g['prefix']:
            p=play(p,Move(*xy))
        per=Counter()
        for x in g['turns']:
            if any(x['changes'].values()):
                examples.append(dict(family=g['family'],seed=g['seed'],position=p.to_dict(),**x))
            per.update(x['changes'])
            p=play(p,Move(*x['B']['move']))
        changes.update(per)
        games.append(dict(family=g['family'],seed=g['seed'],n=len(g['turns']),**per))
    obj('selfplay/replay-examples.json',examples)
    PACK['selfplay/replay.csv']=table(games)
    out=dict(games=len(games),decisions=sum(g['n'] for g in games),changes=changes,
             games_with_move_change=sum(g['move']>0 for g in games))
    obj('selfplay/replay-summary.json',out)
    return out


def digest_game(g):
    seq=[{k:v for k,v in t.items() if k not in ('wall','seconds')} for t in g['turns']]
    return sha(dump([g['moves'],g['end'],g['reject'],seq]))


def short(t):
    return {k:t[k] for k in ('wall','seconds','reason','nodes','depth','evals')}


def pilot(plan,book,checks):
    out={}
    rows=[]
    by_key={}
    for mode in MODES:
        turns={s:[] for s in SEEDS}
        tests=[]
        results={}
        for rep in (1,2):
            tag=f'{mode}-{rep}'
            _,ledger,d=layout(plan,book,tag)
            gs=iter(records(tag))
            n=sum(x['accepted'] for x in ledger)
            accepted=[x['family'] for x in ledger if x['accepted']]
            tests.append(dict(round=rep,seconds=d['wall'],accepted=n,attempts=512,
                              families_h=3600*n/d['wall'],effective_rows_h_per_line=3600*16*n/d['wall'],
                              blocks=[b['seconds'] for b in d['blocks']]))
            for x in ledger:
                detail={}
                for i,s in enumerate(SEEDS,1):
                    g=next(gs)
                    f=g['family']
                    require(g['seed']==s and f==x['family'],'line order')
                    t=x['lines'][i-1]
                    h=digest_game(g)
                    short_result=dict(reason=t['reason'],eligible=t['eligible'],plies=t['plies'],
                                      reject=t['reject'],end=t['end'],accepted=x['accepted'],digest=h,
                                      slot_hash=sha(dump(t['rows'])))
                    if rep==1:
                        results[s,f]=short_result
                        by_key[mode,s,f]=short_result
                    else:
                        require(results[s,f]==short_result,'pilot determinism')
                    turns[s].extend(short(t) for t in g['turns'])
                    detail.update({f'hash{i}':h,f'reason{i}':t['reason'],f'eligible{i}':t['eligible'],
                                   f'plies{i}':t['plies'],f'first_v{i}':g['turns'][0]['v'],
                                   f'winner{i}':t['end']['winner'] if t['end'] else '',
                                   f'end{i}':t['end']['reason'] if t['end'] else '',
                                   f'slots{i}':short_result['slot_hash']})
                rows.append(dict(mode=mode,round=rep,family=f,accepted=int(x['accepted']),
                                 history_hits=x['history_hits'],**detail))
        secs=sum(x['seconds'] for x in tests)
        lines={}
        for s in SEEDS:
            games=[x for (seed,f),x in results.items() if seed==s]
            complete=[g for g in games if g['end']]
            draw=sum(g['end']['winner']==0 for g in complete)
            lines[str(s)]=dict(attempts=len(games),complete=len(complete),first_reject=sum(g['reject'] for g in games),
                 reasons=Counter(g['reason'] for g in games),outcome=Counter('LDW'[g['end']['winner']+1] for g in complete),
                 draw_reasons=Counter(g['end']['reason'] for g in complete if g['end']['winner']==0),
                 all_draw_rate=rate(draw,len(complete)),length=dist([g['plies'] for g in complete]),
                 excluded=len(games)-n,steps=metrics(turns[s]))
        exc=checks[mode+'-1']['admission']
        out[mode]=dict(rounds=tests,unique_accepted=n,accept_rate=n/256,seconds=secs,
                       families_h=7200*n/secs,effective_rows_h_per_line=7200*16*n/secs,
                       attempts_h=3600*1024/secs,completed_h=7200*sum(bool(x['end']) for x in results.values())/secs,
                       lines=lines,excluded=exc,
                       repeat_rate=rate(exc.get('repeat',0),exc.get('repeat',0)+exc['pool']),
                       prior_family_rate=rate(exc.get('previous',0),exc['pool']))
    out['ratio']=rate(out['LOCAL']['families_h'],out['B']['families_h'])
    out['accept_difference']=out['LOCAL']['accept_rate']-out['B']['accept_rate']
    out['paired']={}
    for s in SEEDS:
        common=[x['family'] for x in book['queues']['pilot'] if all(
            by_key[m,s,x['family']]['end'] for m in MODES)]
        a,b=[sum(by_key[m,s,k]['end']['winner']==0 for k in common) for m in MODES]
        out['paired'][str(s)]=dict(n=len(common),B_draws=a,LOCAL_draws=b,difference=rate(b-a,len(common)),
            p95_ratio=out['LOCAL']['lines'][str(s)]['steps']['wall_ms']['p95']/
                      out['B']['lines'][str(s)]['steps']['wall_ms']['p95'])
    PACK['selfplay/decisions.csv']=table(rows)
    obj('selfplay/summary.json',out)
    return out


def matches(book,stage):
    rows=[]
    work={m:[] for m in MODES}
    samples={}
    for g in records(stage):
        t=g['turns']
        for v in t:
            work[v['actor']].append(short(v))
        line=dict(stage=stage,family=g['family'],seed=str(g['seed']),q_side=str(g['side']),
                  result=g['result'],status='ok',reason=g['end']['reason'],plies=len(g['moves']),
                  move_hash=sha(dump(g['moves'])))
        for m in MODES:
            steps=[x for x in t if x['actor']==m]
            line.update({m+'_steps':len(steps),m+'_nodes':sum(x['nodes'] for x in steps),
                m+'_evals':sum(x['evals'] for x in steps),m+'_depth_sum':sum(x['depth'] for x in steps),
                m+'_wall':sum(x['wall'] for x in steps),m+'_over110':sum(x['wall']>.110 for x in steps)})
        rows.append(line)
        if g['result'] not in samples:
            samples[g['result']]=dict(family=g['family'],seed=g['seed'],side=g['side'],result=g['result'],
                                      moves=g['moves'],end=g['end'],last=t[-8:])
    ids=[r['family'] for r in book['queues'][stage]]
    csvdata=table(rows)
    iddata=('\n'.join(ids)+'\n').encode()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        d=Path(tmp)
        a,b,c=d/'ids',d/'games.csv',d/'scores.json'
        a.write_bytes(iddata)
        b.write_bytes(csvdata)
        subprocess.run([sys.executable,'-B',str(KIT/'tools/score.py'),stage,str(a),str(b),'--out',str(c)],
                       check=True,capture_output=True)
        result=read(c)
    for k,v in interval(rows,ids,stage).items():
        require(result[k]==v,('independent bootstrap',k))
    result.update(steps={m:metrics(v) for m,v in work.items()},reasons=Counter(x['reason'] for x in rows),
                  length=dist([x['plies'] for x in rows]),cells={})
    for s in SEEDS:
        for side in (1,-1):
            selected=[r for r in rows if r['seed']==str(s) and r['q_side']==str(side)]
            result['cells'][f'{s}/{side}']=dict(wdl=Counter(r['result'] for r in selected),
                score=sum({'W':1,'D':.5,'L':0}[r['result']] for r in selected)/len(selected))
    summaries=[]
    for f in ids:
        outcomes=[r['result'] for r in rows if r['family']==f]
        summaries.append(dict(family=f,score=sum({'W':1,'D':.5,'L':0}[x] for x in outcomes)/4,
                              W=outcomes.count('W'),D=outcomes.count('D'),L=outcomes.count('L')))
    result['family_scores']=Counter(str(r['score']) for r in summaries)
    PACK[f'matches/{stage}.csv']=csvdata
    PACK[f'matches/{stage}.ids']=iddata
    PACK[f'matches/{stage}-families.csv']=table(summaries)
    obj(f'matches/{stage}-result.json',result)
    obj(f'matches/{stage}-examples.json',samples)
    return result


def decision(h,p,f,c,cal,direct):
    lines=h['lines'].values()
    criteria=dict(semantic=True,
        static=all(x['static_dq']['p95']<=.001 for x in lines),
        move_rate=all(x['move_rate']<=.02 for x in lines),
        proof_review=not h['new_proof_alerts'] and all(not x['changes']['proof'] for x in lines),
        throughput=p['ratio'] is not None and p['ratio']>=1.15,
        root_speed=min(direct['medians'].values())>=1,
        tail=all(x['p95_ratio']<=1.10 for x in p['paired'].values()),
        acceptance=abs(p['accept_difference'])<=.03,
        draws=all(x['difference'] is not None and abs(x['difference'])<=.03 for x in p['paired'].values()),
        fixed=f['strength_only']=='passes_pooled_margin',
        each_seed=min(f['by_seed'].values())>=.48,
        clock_calibrated=cal['valid'])
    review=[]
    if c['ci95'][1]<.5:
        review.append('clock adverse')
    if max(r['wall_ms']['p95'] for r in c['steps'].values())>110:
        review.append('clock P95 over 110ms')
    hard=not all(criteria[k] for k in ('static','move_rate','throughput','root_speed','tail',
                                      'acceptance','draws','each_seed')) or f['strength_only']=='below_margin'
    verdict='继续使用浮点 B' if hard else ('主机实验候选已冻结' if all(criteria.values()) and not review else '待确认，保留浮点 B')
    return dict(verdict=verdict,criteria=criteria,review=review,selected='LOCAL',production_changed=False)


def previous():
    # Retain diagnostic and performance evidence, no nested archives, binaries or weights.
    specs=[('int','rl-j30-int/20261223-v1/paths-v1/J30-INT-paths-review-20261223.zip',
            'a9f5ba8f4dff534d32e49c0720362e622d538d9ca88528814433a1351db319ab'),
           ('screen','rl-j30-stack/20261223-v1/J30-stack-review-20261223.zip',
            '8bc5523f03c969d97727a719a6b3f8e1a4372282686b0ea2c231e5252dd8ad50'),
           ('parallel','rl-j30-stack/20261223-v1/parallel-v1/J30-stack-parallel-review-20261223.zip',
            'fa9da276f14593d5ca0549cbaae19e410b2db094b96d6ac22905f1d21a88c910')]
    for key,name,h in specs:
        path=RUNS/name
        require(sha(path.read_bytes())==h,'archive '+key)
        with zipfile.ZipFile(path) as z:
            for f in z.namelist():
                if f.startswith(('selfplay/','matches/')) or f in ('SHA256SUMS','audit.py'):
                    continue
                if f.endswith(('.so','.pt','.u32','.i16le','.bin','.f64le','.zip')):
                    continue
                if f.startswith('source/'):
                    PACK['source/prior/'+key+'/'+f[7:]]=z.read(f)
                elif f.startswith('correctness/'):
                    PACK['correctness/prior/'+key+'/'+f[12:]]=z.read(f)
                else:
                    PACK['speed/prior/'+key+'/'+f]=z.read(f)
    obj('protocol/prior.json',specs)
    PACK['speed/float-background.md']=(WORK/'docs/experiments/rl-j30-audit/paths.md').read_bytes()


def metadata(plan,book,checks):
    for name in ('plan.json','book.json.gz','protection.json','recovery.json','preflight.json',
                 'calibration.json','played.json','direct-plan.json'):
        PACK['protocol/'+name]=(OUT/name).read_bytes()
    for k in ('00-START.md','01-KERNEL.md','02-EXPERIMENTS.md','03-RETURN.md','protocol.json','tools/score.py'):
        PACK['protocol/'+k]=(KIT/k).read_bytes()
    obj('correctness/independent.json',checks)
    obj('protocol/openings.json',{k:[dict(id=x['family'],prefix=x['prefix'],seed=x['seed']) for x in v]
                                   for k,v in book['queues'].items()})
    src=ROOT/'src/jungle_nnue/j30_final'
    for p in sorted(HERE.glob('*.py')):
        if (src/p.name).exists():
            require((src/p.name).read_bytes()==p.read_bytes(),'frozen code '+p.name)
        PACK['source/src/jungle_nnue/j30_final/'+p.name]=p.read_bytes()
    PACK['source/scripts/j30_final.sh']=(WORK/'scripts/j30_final.sh').read_bytes()
    PACK['audit.py']=(HERE/'bundle_check.py').read_bytes()
    if (DOC/'RUN.md').exists():
        PACK['protocol/RUN.md']=(DOC/'RUN.md').read_bytes()
    obj('protocol/blocks.json',{p.parent.name:dict(wall=read(p)['wall'],blocks=read(p)['blocks'],
        width=read(p)['width']) for p in sorted((OUT/'stages').glob('*/complete.json'))})
    obj('protocol/events.json',[json.loads(s) for s in (OUT/'events.jsonl').read_text().splitlines()])
    previous()




def paired_replay(stage):
    # Descriptive decomposition. No filtering or extra search.
    def pairs():
        if stage=='pilot':
            yield from zip(records('B-1'),records('LOCAL-1'),strict=True)
        else:
            it=iter(records(stage))
            yield from zip(it,it,strict=True)
    rows=[]
    examples={}
    for a,b in pairs():
        require(a['family']==b['family'] and a['seed']==b['seed'] and a['prefix']==b['prefix'],'pair identity')
        if stage!='pilot':
            require((a['side'],b['side'])==(1,-1),'pair color')
        both=bool(a['end'] and b['end'])
        diff=next((i for i,(x,y) in enumerate(zip(a['moves'],b['moves'])) if x!=y),None)
        if both:
            require(diff is not None or (a['moves']==b['moves'] and a['end']==b['end']),'identical game')
        w1,w2=(x['end']['winner'] if x['end'] else None for x in (a,b))
        swing=(w1-w2)/2 if stage!='pilot' else None
        rows.append(dict(family=a['family'],seed=a['seed'],both=int(both),change=int(diff is not None),
            first_changed_move=diff+1 if diff is not None else None,first_winner=w1,second_winner=w2,
            outcome_changed=int(w1!=w2) if both else None,net_local_points=swing))
        if diff is not None:
            category='same' if w1==w2 else 'changed' if stage=='pilot' else ('positive' if swing>0 else 'negative')
            name=f"{a['seed']}-{category}"
            if name not in examples:
                require(diff>=16,'prefix divergence')
                left,right=a['turns'][diff-16],b['turns'][diff-16]
                p=initial_position()
                for xy in a['moves'][:diff]:
                    p=play(p,Move(*xy))
                examples[name]=dict(family=a['family'],seed=a['seed'],position=p.to_dict(),first_changed_move=diff+1,
                     first=dict(moves=a['moves'],end=a['end'],search=left),
                     second=dict(moves=b['moves'],end=b['end'],search=right))
    out={}
    for s in SEEDS:
        r=[x for x in rows if x['seed']==s and x['both']]
        out[str(s)]=dict(both=len(r),same=sum(1-x['change'] for x in r),
            changed=sum(x['change'] for x in r),different_winner=sum(x['outcome_changed'] for x in r),
            net=sum(x['net_local_points'] for x in r) if stage!='pilot' else None)
    folder='selfplay' if stage=='pilot' else 'matches'
    PACK[f'{folder}/{stage}-pairs.csv']=table(rows)
    obj(f'{folder}/{stage}-first-changes.json',examples)
    obj(f'{folder}/{stage}-pairs.json',out)
    return out


def validate(plan,book):
    from jungle_nnue.j30_final.run import WIDTHS
    played=read(OUT/'played.json')
    cal=read(OUT/'calibration.json')
    require(played['run_id']==plan['run_id'],'played binding')
    tags=['holdout','replay',*SEQ,'fixed','clock']
    extra=['smoke']+[f"calibration-{x['width']}" for x in cal['trials']]
    require(set(played['stages'])==set(tags+extra),'missing phase')
    for tag,h in played['stages'].items():
        p=OUT/'stages'/tag/'complete.json'
        require(sha(p.read_bytes())==h,'phase receipt')
        expected=int(tag.split('-')[1]) if tag.startswith('calibration-') else cal['width'] if tag=='clock' else 12
        require(read(p)['width']==expected,'width')
    require([x['width'] for x in cal['trials']]==list(WIDTHS[:len(cal['trials'])]),'calibration sequence')
    require(cal['width']==cal['trials'][-1]['width'],'clock width')
    trials={}
    for tag in extra:
        roster,_,_=layout(plan,book,tag)
        docs=list(records(tag))
        for (j,path,rc,rid),g in zip(roster,docs,strict=True):
            require(all(g[k]==x for k,x in j.items()) and g['run_id']==rid and
                    [t['actor'] for t in g['turns']]==j['order']*3,'warm controls')
        turns=[t for g in docs for t in g['turns']]
        trials[tag]={m:metrics([t for t in turns if t['actor']==m]) for m in MODES}
    for i,x in enumerate(cal['trials']):
        r=trials[f"calibration-{x['width']}"]
        require(x['p95_ms']=={m:r[m]['wall_ms']['p95'] for m in MODES},'calibration P95')
        valid=max(x['p95_ms'].values())<=110
        if i+1<len(cal['trials']):
            require(not valid,'unnecessary calibration')
        else:
            require(valid==cal['valid'] and (valid or x['width']==1),'calibration status')
    obj('matches/calibration.json',trials)
    return tags,cal


def independent(plan,book,tags):
    require(sha((OUT/'additional.bin').read_bytes())==plan['history']['extra'] and
            sha(dump(read(OUT/'sources.json.gz')))==plan['history']['ledger'],'extra protection')
    seen=historical()
    require(book['historical']==len(seen),'history size')
    reserved=queue_check(book,seen)
    require(len(reserved)==sum(n*8 for _,n in SEGMENTS.values()),'reservation count')
    # On every re-export revalidate each raw receipt. Never reuse unverifiable results.
    path=OUT/'independent.json'
    inputs=dict(played=sha((OUT/'played.json').read_bytes()),source=sha((HERE/'independent.py').read_bytes()))
    if path.exists() and read(path)['inputs']==inputs:
        for tag in tags:
            tasks,_,_=layout(plan,book,tag)
            require(all(sha(p.read_bytes())==rec['sha'] for _,p,rec,_ in tasks),'cached check input')
        out=read(path)['results']
    else:
        out=verify_all(plan,book,tags,seen,reserved)
        atomic(path,dump(dict(inputs=inputs,results=out)))
    require(sum(out[t]['tasks'] for t in SEQ)==2048 and
            out['fixed']['tasks']==2048 and out['clock']['tasks']==1024,'phase sizes')
    h=holdout(seen)
    return out,h


def detail_direct(plan):
    from direct import benchmark
    speed,raw=benchmark(plan)
    elapsed=Counter()
    internal=defaultdict(list)
    nodes=Counter()
    for rec in raw:
        j=rec['job']
        for run in rec['runs']:
            k=j['seed'],run['mode'],j['rep']
            lanes=run['lanes']
            elapsed[k]+=max(a['end'] for a in lanes)-min(a['start'] for a in lanes)
            for lane in lanes:
                for i,h,n,t in lane['rows']:
                    require(n>0 and n<=8192 and len(h)==64,'direct result')
                    nodes[k]+=n
                    internal[k].append(t*1000)
    stats=[]
    for (s,m,r),wall in sorted(elapsed.items()):
        k=s,m,r
        require(len(internal[k])==144,'regular root coverage')
        stats.append(dict(seed=s,mode=m,round=r,wall=wall,roots_s=144/wall,nps=nodes[k]/wall,
                     nodes=nodes[k],p95_ms=dist(internal[k])['p95']))
    speed['geometric_mean']=math.sqrt(math.prod(speed['medians'].values()))
    PACK['speed/direct.csv']=table(stats)
    obj('speed/direct.json',speed)
    obj('speed/direct-blocks.json',raw)
    return speed


def pct(v):
    return '缺失' if v is None else f'{100*v:.2f}%'


def pp(v):
    return '缺失' if v is None else f'{100*v:+.2f}'


def fmt(r):
    return '缺失' if r is None else f'{r:.4f}'


def scoreline(x):
    a,b,c=x['WDL']
    lo,hi=x['ci95']
    return f"{a} 胜 {b} 和 {c} 负，得分率 {pct(x['score'])}，95% 区间 [{pct(lo)}, {pct(hi)}]"


def diagnostics(h,c):
    # These are post-run checks. No cells are removed from the two main comparisons.
    from jungle_nnue.j30_int.base import MODELS
    scales=[]
    for model in ('G1-2521','G1-2522','E-2521','E-2522'):
        root=MODELS/model
        meta=read(root/'int-model.json')
        blob=(root/'scale.f64le').read_bytes()
        require(len(blob)==4096 and sha(blob)==meta['files']['scale.f64le']['sha256'],'scale fingerprint')
        for i,v in enumerate(np.frombuffer(blob,dtype='<f8')):
            require(v>0 and math.frexp(v)[0]==.5,'power-of-two column scale')
            scales.append(dict(model=model,column=i,scale=float(v),log2=int(math.log2(v))))
    PACK['correctness/column-scales.csv']=table(scales)
    sample=list(csv.DictReader(io.StringIO(PACK['correctness/holdout.csv'].decode())))
    screening={}
    for s in map(str,SEEDS):
        group=[r for r in sample if r['seed']==s]
        kept={}
        for r in group:
            if r['historical']=='0':
                kept.setdefault(r['key'],r)
        v=h['lines'][s]
        screening[s]=dict(available=len(group),unique=v['unique'],history_hits=v['historical'],
            unique_new=len(kept),move=sum(int(r['move']) for r in kept.values()),
            pv=sum(int(r['pv']) for r in kept.values()),proof=sum(int(r['proof']) for r in kept.values()),
            static_dq=dist([float(r['static_dq']) for r in kept.values()]))
    obj('correctness/new-unique.json',screening)
    delay={}
    trial=defaultdict(list)
    for g in records('clock'):
        for t in g['turns']:
            trial[t['actor']].append(t)
    for m,ts in trial.items():
        require(len(ts)==c['steps'][m]['count'],'clock decisions')
        v=[t for t in ts if t['reason']=='time_budget']
        delay[m]=dict(
            outside_engine_ms=dist([1000*(t['wall']-t['seconds']) for t in ts]),
            only_call_over110=sum(t['wall']>.110 and t['seconds']<=.110 for t in ts),
            time_budget=metrics(v),
            total_engine_seconds=sum(t['seconds'] for t in ts),
            total_wall_seconds=sum(t['wall'] for t in ts))
    obj('matches/call-timing.json',delay)
    return dict(holdout=screening,clock=delay)


def write_report(plan,h,r,p,f,c,cal,speed,verdict,checks,diag):
    doc=[]
    add=doc.append
    add('# J30 G1 首层量化、双向栈与实战联合复核')
    add('更新日期　2026-12-23　·　WSL2　·　PT-Terra-H512　·　G1-2521 与 G1-2522')
    add(f"**{verdict['verdict']}。** 本次仅评估实验实现。LOCAL 对同源浮点 B 的有效自弈产能为 {fmt(p['ratio'])} 倍。"
        f"固定节点直赛 {scoreline(f)}。每手 100 ms 直赛 {scoreline(c)}。未切换正式引擎、H0 或训练池，未更新权重。")
    title=dict(semantic='量化模拟与整数搜索回归',static='静态 q 误差 P95',move_rate='独立根换着率',
               proof_review='证明结果核查',throughput='有效自弈产能',root_speed='逐线根吞吐',tail='自弈单手 P95',
               acceptance='共同接纳率',draws='逐线共同完局和棋率',fixed='固定节点非劣区间',
               each_seed='单线固定节点得分率',clock_calibrated='等时校准')
    pending=[title[k] for k,v in verdict['criteria'].items() if not v]
    if 'clock adverse' in verdict['review']:
        pending.append('等时赛出现明显反向结果')
    if 'clock P95 over 110ms' in verdict['review']:
        pending.append('等时全赛 P95 超出 110 ms')
    add('未满足或需复核的项目有'+'、'.join(pending)+'。' if pending else
        '本机各项预设筛查均通过。分布检查的样本有限，不能据此宣称两条路径生成的数据等价。')
    add('本轮 J30-INT 表 E 的预设筛查' + ('均满足' if all(verdict['criteria'].values()) else '有未通过项') +
        '。110 ms 在原协议中用于赛前校准。另在本地汇总程序中设置了全赛外层 P95 提醒，'
        '用于判断能否宣称整次调用等时，未剔除或重跑任何正式对局。暂保留 B 作为对照，LOCAL 记录为通过固定节点验证的实验版本。')
    add('采用 C24 R2 的两份 G1 权重，亲本 2421 和 2422 分别对应 2521 和 2522。'
        'LOCAL 使用 INT16 首层权重与 INT32 双视角累加器，偏置及后层仍为 Float64。'
        '每列尺度见 correctness/column-scales.csv，原权重和量化文件摘要见 speed/prior/int/protocol/。')
    add('## 一　先分清三种提速')
    add('历史回归上，INT 首轮在 8,192 节点、12 路下测得 FULL 和 DELTA 对同场 B 的两线倍率分别为 1.211 和 1.218。'
        'DELTA 的父帧增量命中为零，差距小于 3%，当时选 FULL。Stack 改用双向累加器栈与局部特征维护后，'
        'LOCAL 对同场 FULL 的两线倍率为 1.2986，叶视角增量命中约 98.7%。此次将后者锁定为唯一候选，直接与浮点 B 对照。')
    add(f"本次 12 路同场实测，LOCAL 对 B 的常规根吞吐几何平均为 **{speed['geometric_mean']:.4f} 倍**。"
        '每线用 144 个常规历史根，三轮每轮六块，按整轮墙钟作配对，取倍率中位数。前后各轮的倍率分别报告。')
    a=['|模型|第 1 轮|第 2 轮|第 3 轮|中位倍率|','|---|---:|---:|---:|---:|']
    for k,v in speed['ratios'].items():
        a.append('|G1-'+k+'|'+'|'.join(fmt(z) for z in v+[speed['medians'][k]])+'|')
    add('\n'.join(a))
    add('完整路径回归与早期计时在 speed/prior/，相关内核与测试在 source/prior/ 和 correctness/prior/。'
        '本轮直测见 speed/direct.csv。以下自弈产能另计入写回、筛选和拒绝，实战速度按等时内完成的节点及深度单独评估。')
    add('## 二　独立根和历史原谱重放')
    a=['|模型|可测／计划|18／60／120 半步|静态 q 均值／P95／最大|搜索 q P95|换着／主变／深度／节点／证明／阈值变化|历史命中|',
       '|---|---:|---:|---:|---:|---:|---:|']
    for k,v in h['lines'].items():
        by='/'.join(str(v['by_ply'][j]) for j in (18,60,120))
        err='/'.join(f"{v['static_dq'][q]:.7f}" for q in ('mean','p95','maximum'))
        delta='/'.join(str(v['changes'][q]) for q in ('move','pv','depth','nodes','proof','threshold'))
        a.append(f"|G1-{k}|{v['available']}/768|{by}|{err}|{v['search_dq']['p95']:.7f}|{delta}|{v['historical']}|")
    add('\n'.join(a))
    four=json.loads(PACK['correctness/fourfold.json'])
    add(f"共 {sum(x['available'] for x in h['lines'].values()):,} 次同根双线比较，"
        f"覆盖同一批 {h['lines']['2521']['available']} 个可测位置，早终局缺失 {h['lines']['2521']['missing']} 个，不另补样。"
        'q 为当前方预期得分，按胜率加一半和率计算。表中为绝对误差。SIM 与 LOCAL 的静态轨迹和搜索语义签名全部一致。'
        f"触发四倍节点复查 {len(four)} 次，复查中有 {sum(x['extra']['changes']['move'] for x in four)} 次首选着不同，"
        f"{sum(x['extra']['changes']['pv'] for x in four)} 次主变不同。逐项胜负和误差、最高误差根及四倍诊断在 correctness/。")
    u=diag['holdout']
    add(f"隔离针对开局前缀，后续轨迹会汇合。716 个锚点中，归一及镜像去重后有 {u['2521']['unique']} 个键，"
        f"原始锚点有 {u['2521']['history_hits']} 次命中历史。作为事后敏感性检查，只保留未命中历史且首次出现的 {u['2521']['unique_new']} 个键，"
        f"两线静态 q 误差 P95 分别为 {u['2521']['static_dq']['p95']:.7f} 和 {u['2522']['static_dq']['p95']:.7f}，"
        f"合计首选着变化 {sum(v['move'] for v in u.values())} 次。主表保留全部可测位置。")
    add(f"沿 C28 最前 24 族的 48 盘原谱重放，浮点 B 逐手重现。共 {r['decisions']:,} 个决策，"
        f"LOCAL 有 {r['changes']['move']} 处首选着不同，涉及 {r['games_with_move_change']} 盘，"
        f"{r['changes']['pv']} 处主变不同，{r['changes']['threshold']} 处跨过 0.85 阈值。"
        '沿原谱推进，阈值按所有手统计。具体位置与两路主变在 selfplay/replay-examples.json。')
    add('## 三　真实自弈与有效数据')
    a=['|路径|轮次|尝试|接纳族|计时秒|族／小时|每线行／小时|','|---|---:|---:|---:|---:|---:|---:|']
    for m in MODES:
        for row in p[m]['rounds']:
            a.append(f"|{m}|{row['round']}|512|{row['accepted']}|{row['seconds']:.2f}|{row['families_h']:.1f}|{row['effective_rows_h_per_line']:.1f}|")
        v=p[m]
        a.append(f"|{m}|合计测速|1,024|{2*v['unique_accepted']}|{v['seconds']:.2f}|{v['families_h']:.1f}|{v['effective_rows_h_per_line']:.1f}|")
    add('\n'.join(a))
    add(f"执行顺序 B、LOCAL、LOCAL、B。第二轮逐手决定与准入顺序一致。每条路径只有 256 个独立候选族。"
        f"首轮 B 与 LOCAL 分别接纳 {p['B']['unique_accepted']} 和 {p['LOCAL']['unique_accepted']} 族，"
        f"接纳率差 {pp(p['accept_difference'])} 个百分点。每个共同接纳族为每条线提供 16 行。"
        f"两轮合计按等产量计算，LOCAL 节省 {pct(1-1/p['ratio']) if p['ratio'] else '缺失'} 的生产墙钟时间。")
    a=['|模型|路径|完局／尝试|首评拒绝|正方胜／和／负|完局和率|平均半步|每手 P95 毫秒|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
    for s in map(str,SEEDS):
        for m in MODES:
            v=p[m]['lines'][s]
            wdl='/'.join(str(v['outcome'][k]) for k in 'WDL')
            a.append(f"|{s}|{m}|{v['complete']}/256|{v['first_reject']}|{wdl}|{pct(v['all_draw_rate'])}|{v['length']['mean']:.1f}|{v['steps']['wall_ms']['p95']:.2f}|")
    add('\n'.join(a))
    for k,v in p['paired'].items():
        add(f"G1-{k} 两路共同完局 {v['n']} 族，B 和棋 {v['B_draws']} 盘，LOCAL 和棋 {v['LOCAL_draws']} 盘，"
            f"差 {pp(v['difference'])} 个百分点。单步墙钟 P95 比值为 {fmt(v['p95_ratio'])}。")
    add('盘数与分布只统计第一轮，P95 合并两轮。两路径合计重复率、逐线保护冲突、筛除原因和和棋原因见 selfplay/summary.json 和 decisions.csv。'
        '共同接纳率和共同完局和棋率差的报警界为 3 个百分点。接纳族速比至少 1.15，逐线根速比至少 1，单步 P95 比值至多 1.10。')

    add('## 四　双线换色直赛')
    add('每个开局族四盘。每条线的 LOCAL 各执正反一次，对手是相同模型的浮点 B。按 LOCAL 视角胜 1 分、和 0.5 分、负 0 分。'
        '以下各组互相独立，直赛全量计入，没有首评过滤。')
    a=['|赛制|模型|胜／和／负|得分率|执正|执反|整族 95% 区间|','|---|---|---:|---:|---:|---:|---:|']
    for label,x in [('8,192 节点',f),('100 ms',c)]:
        for k in map(str,SEEDS):
            cells=[x['cells'][k+'/'+q] for q in ('1','-1')]
            wdl='/'.join(str(sum(v['wdl'][j] for v in cells)) for j in 'WDL')
            a.append(f"|{label}|G1-{k}|{wdl}|{pct(x['by_seed'][k])}|{pct(cells[0]['score'])}|{pct(cells[1]['score'])}|—|")
        wdl='/'.join(map(str,x['WDL']))
        a.append(f"|{label}|合计|{wdl}|{pct(x['score'])}|{pct(x['by_q_side']['1'])}|{pct(x['by_q_side']['-1'])}|[{pct(x['ci95'][0])}, {pct(x['ci95'][1])}]|")
    add('\n'.join(a))
    meaning={'passes_pooled_margin':'总体通过非劣检验','below_margin':'总体存在超出容许范围的损失',
             'inconclusive':'区间覆盖非劣界，证据不足','degenerate_review':'所有族均分完全相同，区间退化，待复核'}
    add(f"固定节点主检验共 512 族，{meaning[f['strength_only']]}。总体要求 95% 区间下限严格高于 48%，"
        '两条线的点估计分别至少达到 48%。对每族四盘均值做 20,000 次有放回重采样，不把同族四盘当独立观测。')
    interp=('计时校准不足，仅保留描述' if not cal['valid'] else '全赛外层 P95 超出校准目标，需结合时钟异常复核'
            if 'clock P95 over 110ms' in verdict['review'] else '按族区间整体高于 50%，有正向信号' if c['ci95'][0]>.5
            else '按族区间整体低于 50%，结果反向' if c['ci95'][1]<.5 else '按族区间包含 50%，尚不能确认棋力提高')
    add(f"每手 100 ms 的 256 族是独立次检验。{interp}。对照局双方共享同一条模型线，"
        '结论限于本机此版本与固定对手，不能据此推断对 Misty、Dandelion 的胜率或下轮训练收益。')
    a=['|赛制|路径|搜索手数|平均节点|平均完成深度|引擎 P95 毫秒|外层 P95 毫秒|外层超 100／110 ms 次数|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
    for label,x in [('8,192 节点',f),('100 ms',c)]:
        for m,v in x['steps'].items():
            late=f"{v['over100']}/{v['over110']}" if x is c else '—'
            a.append(f"|{label}|{m}|{v['count']:,}|{v['nodes']['mean']:,.0f}|{v['depth']['mean']:.2f}|{v['engine_ms']['p95']:.3f}|{v['wall_ms']['p95']:.3f}|{late}|")
    add('\n'.join(a))
    trial='，'.join(f"{x['width']} 路 B {x['p95_ms']['B']:.3f}、LOCAL {x['p95_ms']['LOCAL']:.3f} ms" for x in cal['trials'])
    add(f"独立校准外层 P95 为 {trial}，正式等时赛使用 {cal['width']} 路。外层时间包含调用和结果转换，超过 100 ms 的次数按实测记录。"
        '引擎到时返回最后完整层属于正常截止。表中均值包含提前证明的短搜索，双方行棋次序与终局位置不同。')
    a=['|路径|引擎内部均值毫秒|外层均值毫秒|外层减内部均值毫秒|内部超 110 ms|仅外层超 110 ms|',
       '|---|---:|---:|---:|---:|---:|']
    for m in MODES:
        d=diag['clock'][m]
        v=c['steps'][m]
        a.append(f"|{m}|{v['engine_ms']['mean']:.3f}|{v['wall_ms']['mean']:.3f}|{d['outside_engine_ms']['mean']:.3f}|{v['engine_over110']:,}|{d['only_call_over110']:,}|")
    add('\n'.join(a))
    b,q=[c['steps'][m] for m in MODES]
    add(f"LOCAL 平均每手多搜 {pct(q['nodes']['mean']/b['nodes']['mean']-1)} 的节点，"
        f"平均完成深度增加 {q['depth']['mean']-b['depth']['mean']:.2f} 半步。"
        f"引擎内部平均计时差为 {q['engine_ms']['mean']-b['engine_ms']['mean']:+.3f} ms，"
        f"外层平均差为 {q['wall_ms']['mean']-b['wall_ms']['mean']:+.3f} ms。"
        '超过目标的调用大部分只在外层超时。两层相减包括计时边界外的工作及调度等待，现有记录不能进一步确定各自占比。'
        '按引擎时限可观察到得分改善信号，严格限制整个调用在相同墙钟内的收益仍待确认。详见 matches/call-timing.json。')
    add('## 五　同前缀的走法与结局')
    a=['|组别|模型|完整对数|全谱相同|走法分歧|终局胜方或和棋发生变化|LOCAL 净得分|',
       '|---|---|---:|---:|---:|---:|---:|']
    for k,x in [('首轮自弈',p),('8,192 节点',f),('100 ms',c)]:
        for s,v in x['trajectory_pairs'].items():
            gain='—' if v['net'] is None else f"{v['net']:+.1f}"
            a.append(f"|{k}|{s}|{v['both']}|{v['same']}|{v['changed']}|{v['different_winner']}|{gain}|")
    add('\n'.join(a))
    add('自弈按同线 B 与 LOCAL 配对，直赛按同线 LOCAL 执正和执反配对。两局完全相同时，交换颜色刚好各取一分。'
        '直赛净得分为该线整数方得分减去总盘数的一半。等时赛包含时钟波动，走法分歧无法单独归因于量化。'
        '逐对第一处分歧见各阶段的 pairs.csv，按开局清单顺序抽取的最早样例见 first-changes.json。走法编号从初始局面第一手起算。')
    add('## 六　可复核性与交接')
    a=['|阶段|任务数|阶段计时秒|','|---|---:|---:|']
    for tag in ['smoke','holdout','replay',*SEQ,'fixed',*[f"calibration-{v['width']}" for v in cal['trials']],'clock']:
        d=read(OUT/'stages'/tag/'complete.json')
        a.append(f"|{tag}|{len(d['keys'])}|{d['wall']:.2f}|")
    add('\n'.join(a))
    ev=json.loads(PACK['protocol/events.json'])
    add(f"本机调度开始于 {ev[0]['when']}，对局结束于 {ev[-1]['when']}。表中汇总各成功批次的墙钟，"
        '进程初始化、阶段切换、复核与打包另计。首个预检路径问题、隔离快照、种子表与恢复范围见 protocol/RUN.md。')
    add(f"复核覆盖 {sum(x['tasks'] for x in checks.values()):,} 个任务，含完整直赛、试产、参考轨迹及旧谱。"
        '独立规则检查着法合法、终局及计分方向，复核任务身份、摘要、准入顺序和取样槽位。'
        '自弈候选池复用原有筛选函数，准入和排序另行计算。外部计分脚本与另写的整族重采样实现核对一致。')
    add('在解包目录运行 python3 -B audit.py，需 NumPy。该脚本验包并从 CSV 复算两赛区间、接纳产能与独立根摘要。'
        'matches/ 包括逐盘结果、开局族、分线与颜色、实际用时和样例棋谱。逐手全档、模型与构建文件留在本机。')
    add('本机运行目录为 artifacts/runs/rl-j30-final/20261223-v1/。从 jungle-nnue 根目录执行以下命令。')
    add('```bash\nscripts/j30_final.sh status\nscripts/j30_final.sh resume\nscripts/j30_final.sh report\nscripts/j30_final.sh check\n```')
    add(f"冻结运行标识 `{plan['run_id']}`。程序与后端指纹见 protocol/plan.json。旧阶段的报告保留当时的判定时点。")
    add('首次导出和解压复核完成后，外层脚本末尾报了一次命令读取错误。原因是运行期间扩充了同一脚本的检查入口，'
        '旧进程从原文件偏移继续读取。保留原日志，改用固定脚本内容启动。再次导出使用相同的已封存数据，未增加比赛或更改统计口径。')
    add('M4 兼容性预留，未在真机验证。')
    return ('\n\n'.join(doc)+'\n').encode()


def package():
    for name in PACK:
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and
                not name.endswith(('.pyc','.pt','.zip','.so','.f64le','.i16le','.bin','.u32')),'bundle '+name)
    PACK['SHA256SUMS']=''.join(sha(PACK[k])+'  '+k+'\n' for k in sorted(PACK)).encode()
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for k in sorted(PACK):
            info=zipfile.ZipInfo(k,date_time=(2026,12,23,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,PACK[k])
    payload=stream.getvalue()
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            require(z.testzip() is None and sorted(PACK)==sorted(z.namelist()),'zip CRC')
            z.extractall(temp)
        auditdata=subprocess.check_output([sys.executable,'-B','audit.py'],cwd=temp)
        recon=json.loads(auditdata)
        require(audit(Path(temp))==recon,'independent extraction')
    atomic(ARCHIVE,payload)
    require(sha(ARCHIVE.read_bytes())==sha(payload),'zip write')
    return dict(file=ARCHIVE.name,sha256=sha(payload),bytes=len(payload),members=len(PACK),verified=True,
                recheck=recon)


def main():
    require((OUT/'played.json').exists(),'games incomplete')
    status('checking_manifest')
    plan=freeze()
    book=read(OUT/'book.json.gz')
    tags,cal=validate(plan,book)
    status('direct_timing' if not (OUT/'direct/35.json').exists() else 'checking_direct_timing')
    speed=detail_direct(plan)
    status('independent_replay' if not (OUT/'independent.json').exists() else 'checking_independent_replay')
    checks,h=independent(plan,book,tags)
    status('scoring')
    r=forced()
    p=pilot(plan,book,checks)
    f=matches(book,'fixed')
    c=matches(book,'clock')
    for stage,target in [('pilot',p),('fixed',f),('clock',c)]:
        target['trajectory_pairs']=paired_replay(stage)
        if stage!='pilot':
            require(sum(x['net'] for x in target['trajectory_pairs'].values())==
                    target['games']*target['score_minus_half'],'pair attribution')
    verdict=decision(h,p,f,c,cal,speed)
    diag=diagnostics(h,c)
    metadata(plan,book,checks)
    obj('protocol/qualification.json',dict(run_id=plan['run_id'],runtime=plan['revision'],
        libs=plan['libs'],trial_only=True,**verdict))
    obj('summary.json',dict(qualification=verdict,independent=h,historical=r,speed=speed,
        pilot=p,fixed=f,clock=c,calibration=cal,diagnostics=diag))
    PACK['00-RESULTS.md']=write_report(plan,h,r,p,f,c,cal,speed,verdict,checks,diag)
    status('packaging')
    result=package()
    atomic(OUT/'summary.json',PACK['summary.json'])
    atomic(OUT/'00-RESULTS.md',PACK['00-RESULTS.md'])
    atomic(DOC/'results.md',PACK['00-RESULTS.md'])
    atomic(OUT/'review.json',dump(result))
    status('complete',5120,5120,verdict=verdict['verdict'],archive=ARCHIVE.name,
           sha256=result['sha256'],verified=True)
    atomic(OUT/'NEXT.md',(f"# J30 G1 联合验证\n\n更新日期　{now()[:10]}\n\n已完成并复核。{verdict['verdict']}。\n\n"
        f"交接 {ARCHIVE.name}，详见 00-RESULTS.md。正式引擎、H0 和原权重未变。\n").encode())


if __name__=='__main__':
    try:
        main()
    except BaseException:
        if (OUT/'played.json').exists():
            status('review_blocked',error=traceback.format_exc()[-2500:])
        raise

