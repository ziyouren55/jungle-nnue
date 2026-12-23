"""Recompute path metrics from per-root and per-game records."""
import csv
import math
import sys
from pathlib import Path
from statistics import mean

from jungle_nnue.engine.rules import initial_position, Move, play, adjudicate
from .benchmark import (N, LABELS, WIDTHS, BUDGETS, ROOT, OLD, NIGHT, signatures, signature,
                        read, require, ref_game, digest, save)
from .replay import select


def pct95(values):
    return sorted(values)[math.ceil(len(values)*.95)-1]


def write_csv(dest, rows):
    with dest.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify_root(d,mode,previous):
    require(d['root_restored'] and d['cache_stats']['restored'] and
            d['cache_stats']['pushes']==d['cache_stats']['pops'], 'restoration')
    require(d['completed_depth']==len(d['iterations']) and d['pv']==d['iterations'][-1]['pv']
            and d['value']==d['iterations'][-1]['value'] and d['pv'][0]==d['move'], 'PV')
    require(d['seconds']>0 and d['nodes']>0 and d['tt_capacity']==50000,'limits')
    if mode=='B':
        require(not d['cache_stats']['delta_views'] and not d['cache_stats']['copy_bytes'],'delta')
    if previous is not None:
        require(d['nodes']==previous['nodes'] and d['value']==previous['value'] and
                d['iterations'][-1]['pv']==previous['pv'] and d['tt_hits']==previous['tt_hits'],
                'independent field mismatch')


def roots_summary(out, plan):
    rows = []
    evidence = []
    for label in LABELS:
        for budget in BUDGETS:
            reference = None
            for w in WIDTHS:
                doc = read(out/f'w{w}-{label}-{budget}.json.gz')
                require((doc['label'],doc['budget'],doc['width'])==(label,budget,w), 'mislabel')
                sig = signatures(doc)
                if reference is None:
                    reference = sig
                require(sig==reference,'concurrency mismatch')
                summary = {}
                records = {}
                for m in 'AB':
                    seconds = 0.
                    peak = 0
                    data = {}
                    for block in doc['rounds']:
                        if block['path'] != m:
                            continue
                        lanes = block['lanes']
                        require(len(lanes)==w,'lane count')
                        seconds += max(x['end'] for x in lanes)-min(x['start'] for x in lanes)
                        peak = max(peak,max(x['peak_kib'] for x in lanes))
                        for lane in lanes:
                            for x in lane['rows']:
                                i,d=x['index'],x['record']
                                verify_root(d,m,records.get(i))
                                require(d['nodes']<=budget,'node cap')
                                data[i] = d
                                evidence.append(dict(model=label,nodes_cap=budget,workers=w,path=m,index=i,
                                                     nodes=d['nodes'],seconds=d['seconds'],depth=d['completed_depth'],
                                                     value=d['value'],tt_hits=d['tt_hits'],signature=x['signature']))
                    require(len(data)==N,'incomplete batch')
                    records.update(data)
                    values=list(data.values())
                    nodes=sum(x['nodes'] for x in values)
                    elapsed=[x['seconds'] for x in values]
                    sum_field=lambda k: sum(x['cache_stats'][k] for x in values)
                    summary[m]=dict(nodes=nodes, wall=seconds, nps=nodes/seconds,
                                    engine_nps=nodes/sum(elapsed), mean_ms=mean(elapsed)*1000,
                                    p95_ms=pct95(elapsed)*1000, depth=mean(x['completed_depth'] for x in values),
                                    peak_worker_mib=peak/1024, delta=sum_field('delta_views'),
                                    full=sum_field('full_views'), frames=sum_field('frames_ready'))
                a,b=summary['A'],summary['B']
                row=dict(model=label,workers=w,budget=budget,roots=N,
                         ratio=b['nps']/a['nps'],engine_ratio=b['engine_nps']/a['engine_nps'])
                for m in 'AB':
                    row.update({m+'_'+key:v for key,v in summary[m].items()})
                rows.append(row)
    write_csv(out/'throughput.csv',rows)
    write_csv(out/'per-root.csv',evidence)
    return rows


def replay_summary(out):
    rows=[]
    for group,jobs in select().items():
        ref_dir = OLD/'raw/train' if group=='G1' else NIGHT/'raw/external'
        expected = {}
        for mode in 'AB':
            directory = out/f'replay-{group}-{mode}'
            r = read(directory/'batch.json')
            require(len(r['records'])==len(jobs) and r['seconds']>0, 'replays')
            students, opponents = [], []
            for job,item in zip(jobs,r['records']):
                key=job['key']
                file = directory/(key+'.json.gz')
                require(digest(file.read_bytes())==item['sha256'],'game digest')
                g = read(file)
                ref = ref_game(ref_dir,key,job['sha'])
                require(all(g[k]==v for k,v in job.items()) and g['mode']==mode,'binding')
                require(g['prefix']==ref['prefix'] and g['end']==ref['end'] and
                        g['result']==ref['result'] and len(g['turns'])==len(ref['turns']), 'replay')
                p = initial_position()
                for move in ref['prefix']:
                    p=play(p,Move(*move))
                for i,(turn,old) in enumerate(zip(g['turns'],ref['turns'])):
                    is_misty = turn['actor']=='Misty'
                    keys = ('move','score_cp','completed_depth','nodes','request_fen','request_go') if is_misty else (
                            'move','depth','v','pv','nodes','evals','den','reason')
                    require(all(turn[k]==old[k] for k in keys) and turn['move']==ref['moves'][i+16], 'turn')
                    if is_misty:
                        opponents.append(turn['seconds'])
                    else:
                        students.append(turn['seconds'])
                        require(expected.setdefault((key,i),turn['signature'])==turn['signature'], 'game signature')
                    p=play(p,Move(*turn['move']))
                require(adjudicate(p).to_dict()==ref['end'],'adjudication')
            valid=sum(j['admitted'] for j in jobs)
            require(valid==r['admitted'] and len(students)+len(opponents)==r['searched'],'counts')
            rows.append(dict(group=group,path=mode,workers=r['workers'],games=len(jobs),valid=valid,
                             wall=r['seconds'],games_per_hour=len(jobs)*3600/r['seconds'],
                             valid_per_hour=valid*3600/r['seconds'],student_plies=len(students),
                             opponent_plies=len(opponents),student_p95_ms=pct95(students)*1000,
                             student_seconds=sum(students),opponent_seconds=sum(opponents),
                             peak_worker_mib=max(x['peak_kib'] for x in r['records'])/1024))
    write_csv(out/'replay.csv',rows)
    return rows


def main(out):
    plan=read(out/'plan.json')
    for f,sha in plan['code'].items():
        require(digest((ROOT/f).read_bytes())==sha,'source changed')
    for lib in [plan['misty'],plan['models']['library'],*plan['libs'].values()]:
        require(digest((ROOT/lib['path']).read_bytes())==lib['sha256'],'binary')
    for model in plan['models']['models'].values():
        p=ROOT/model['artifact']['path']
        require(digest(p.read_bytes())==model['artifact']['sha256'],'model')
        for k in ['weights.f64','relations.u32']:
            require(digest((p.parent/k).read_bytes())==read(p)[k]['sha256'], k)
    num=read(out/'numeric.json')
    require([x['label'] for x in num]==LABELS,'labels')
    for n in num:
        require(n['exact'] and len(set(n['raw_hashes']))==1 and
                all(len(v)==3 and all(t['restored'] for t in v) for v in n['interrupts'].values()),'numeric')
    sparse = read(out/'sparse-roots.json')
    require(len(sparse)==12 and not {s['family'] for s in sparse} & {r['family'] for r in plan['roots']},
            'sparse roots not independent')
    for label in LABELS:
        rows=read(out/f'endgames-{label}.json.gz')
        require(len(rows)==24 and {(r['family'],r['budget']) for r in rows}==
                {(s['family'],b) for s in sparse for b in BUDGETS},'endgame sample')
        for r in rows:
            require(signature(r['A'])==signature(r['B']),'endgame divergence')
    stats=roots_summary(out,plan)
    games=replay_summary(out)
    result=dict(families=len({r['family'] for r in plan['roots']}),
                extra_endgame_searches=2*len(LABELS)*len(BUDGETS)*len(sparse),
                measured_searches=sum(x['roots']*2 for x in stats), sign_mismatches=0,
                numerics=sum(sum(x['counts'][k] for k in ('initial','push','pop')) for x in num),
                replays=sum(x['games'] for x in games), games=games)
    save(out/'summary.json',result)
    print(result)


if __name__=='__main__':
    main(Path(sys.argv[1]))

