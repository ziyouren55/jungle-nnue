"""Export hash-bound E6 confirmation and external evidence after independent verify."""
import csv
from hashlib import sha256
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'artifacts/runs/engine-search'
def read(p):return json.loads(p.read_text())
def digest(p):return sha256(p.read_bytes()).hexdigest()
def record(p,identity):
    r=read(p);body={k:v for k,v in r.items() if k not in ('identity','check')}
    if r['identity']!=identity or r['check']!=sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest():raise ValueError('E6 record changed: '+str(p))
    return r

def export_main(model):
    slug=model.lower();base=RUNS/f'e6-{slug}-v1';p=read(base/'protocol.json');identity=digest(base/'protocol.json');s=record(base/'summary.json',identity);status=read(base/'status.json')
    if status['state']!='completed' or (base/'failure.json').exists() or p['model_name']!=model or s['valid_games']!=192:raise ValueError('E6 '+model+' not complete')
    pilot=read(RUNS/'simd-v2/protocol.json')
    if p['models']['M1']!=pilot['models'][model] or p['library']!=pilot['library'] or p['baseline_library']!=pilot['baseline_library']:raise ValueError('E6 frozen model/library differs')
    accepted=set(s['accepted']);raw=[record(f,identity) for f in sorted(base.glob('game-*.json'))];games=[g for g in raw if g['opening_family'] in accepted]
    message=f'verified E6 {model} confirmation: 192 valid games, {len(raw)} raw games'
    if (base/'verify.log').read_text().strip()!=message:raise ValueError('E6 verify missing')
    with (base/'games.csv').open() as stream:rows=list(csv.DictReader(stream))
    expected=[]
    for g in games:
        expected.append(dict(id=g['id'],opening_family=g['opening_family'],opening_seed=g['opening_seed'],native_colour='black' if g['sides'][0]=='simd-native' else 'white',winner=g['log']['result']['winner'],reason=g['log']['result']['reason'],score_native=g['score_native'],plies=len(g['log']['moves']),cpu=g['lane']['cpu']))
    if {int(r['id']):r for r in rows}!={r['id']:{k:str(v) for k,v in r.items()} for r in expected} or len(rows)!=192:raise ValueError('E6 CSV rows differ')
    colours={}
    for color in ('black','white'):
        scores=[g['score_native'] for g,e in zip(games,expected) if e['native_colour']==color]
        colours[color]=dict(games=len(scores),wins=scores.count(1.),draws=scores.count(.5),losses=scores.count(0.),score=sum(scores)/len(scores))
        if len(scores)!=96 or colours[color]['score']!=s['by_colour'][color]:raise ValueError('E6 color statistics differ')
    out=dict(experiment_date=p['experiment_date'],revision=p['revision'],model_name=model,summary={k:v for k,v in s.items() if k not in ('identity','check')},raw_games=len(raw),used_seconds=status['used'],technical_failures=0,
             models=p['models'],library=p['library'],baseline_library=p['baseline_library'],protocol_sha256=identity,summary_sha256=digest(base/'summary.json'),csv_sha256=digest(base/'games.csv'),
             verification=dict(command=f'bash scripts/engine_e6_main.sh verify {slug}',result=message,sha256=digest(base/'verify.log')),by_colour_counts=colours,
             game_evidence=[dict(id=g['id'],family=g['opening_family'],included=g['opening_family'] in accepted,path=str((base/f"game-{g['id']:03}.json").relative_to(ROOT)),sha256=digest(base/f"game-{g['id']:03}.json")) for g in raw],
             raw_decisions=sum(len(g['turns']) for g in raw),raw_final_pv_steps=sum(len(t['result']['pv']) for g in raw for t in g['turns']),raw_iteration_pv_steps=sum(len(i['pv']) for g in raw for t in g['turns'] for i in t['result']['iterations']),pilot_in_primary=False)
    dest=ROOT/f'docs/experiments/engine-search-v1/e6-{slug}-summary.json';dest.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n');return out

def export_external():
    base=RUNS/'e6-external-v1';p=read(base/'protocol.json');identity=digest(base/'protocol.json');s=record(base/'summary.json',identity);status=read(base/'status.json')
    if status['state']!='completed' or s['status']!='completed' or s['valid_games']!=384 or (base/'failure.json').exists():raise ValueError('E6 external incomplete')
    raw=[record(f,identity) for f in sorted(base.glob('game-*.json'))];accepted=set(s['accepted']);games=[g for g in raw if g['opening_family'] in accepted]
    message=f'verified E6 external: 384 valid games, {len(raw)} raw games'
    if (base/'verify.log').read_text().strip()!=message:raise ValueError('E6 external verify missing')
    colours={}
    for tier in ('Misty-D4','Misty-T100'):
        colours[tier]={}
        for arm in ('direct_den-native','simd-native'):
            colours[tier][arm]={}
            for color,side in (('black',1),('white',-1)):
                scores=[g['score_student'] for g in games if g['tier']==tier and g['arm']==arm and g['student_side']==side]
                if len(scores)!=48:raise ValueError('E6 external color count differs')
                colours[tier][arm][color]=dict(games=48,wins=scores.count(1.),draws=scores.count(.5),losses=scores.count(0.),score=sum(scores)/48)
                if colours[tier][arm][color]['score']!=s['tiers'][tier]['arms'][arm]['by_colour'][color]:raise ValueError('external color score differs')
    out=dict(experiment_date=p['experiment_date'],revision=p['revision'],summary={k:v for k,v in s.items() if k not in ('identity','check')},used_seconds=status['used'],models=p['models'],library=p['library'],baseline_library=p['baseline_library'],misty=p['misty'],tiers=p['tiers'],protocol_sha256=identity,summary_sha256=digest(base/'summary.json'),csv_sha256=digest(base/'games.csv'),
             verification=dict(command='bash scripts/engine_e6_external.sh verify',result=message,sha256=digest(base/'verify.log')),by_colour_counts=colours,
             game_evidence=[dict(id=g['id'],family=g['opening_family'],included=g['opening_family'] in accepted,path=str((base/f"game-{g['id']:03}.json").relative_to(ROOT)),sha256=digest(base/f"game-{g['id']:03}.json"),stderr=g['misty_stderr']) for g in raw],raw_student_decisions=sum(t['actor']=='student' for g in raw for t in g['turns']),raw_misty_decisions=sum(t['actor']=='misty' for g in raw for t in g['turns']))
    (ROOT/'docs/experiments/engine-search-v1/e6-external-summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n');return out
def export_interface():
    engineering=RUNS/'e6-engineering-v2';tests=read(engineering/'summary.json')
    old=read(RUNS/'e6-http-v1/summary.json');new=read(RUNS/'e6-http-v2/summary.json')
    if not tests['passed'] or not old['passed'] or not new['passed'] or len(new['checks'])!=13 or len(set(new['persistent_process_pids']))!=1:raise ValueError('E6 interface checks incomplete')
    if digest(engineering/'tests.log')!=tests['tests_log_sha256']:raise ValueError('E6 test log changed')
    for run,summary in [('e6-http-v1',old),('e6-http-v2',new)]:
        if digest(RUNS/run/'responses.json')!=summary['responses_sha256']:raise ValueError('E6 HTTP responses changed')
    out=dict(experiment_date=new['date'],revision=new['revision'],engineering=tests,http_v1=old,http_v2=new,
             evidence=[dict(path=str(path.relative_to(ROOT)),sha256=digest(path)) for path in (engineering/'tests.log',engineering/'summary.json',RUNS/'e6-http-v1/summary.json',RUNS/'e6-http-v1/responses.json',RUNS/'e6-http-v2/summary.json',RUNS/'e6-http-v2/responses.json')],
             acceptance='engineering and opt-in HTTP passed; independent match promotion remains separate')
    (ROOT/'docs/experiments/engine-search-v1/e6-interface-summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n');return out

def export_deferred_external():
    base=RUNS/'e6-external-v1';s=read(base/'deferred.json')
    if s['state']!='deferred_by_user' or (base/'protocol.json').exists() or (base/'status.json').exists() or list(base.glob('game-*.json')):raise ValueError('External stage is not an unstarted user deferral')
    return dict(**s,evidence=dict(path=str((base/'deferred.json').relative_to(ROOT)),sha256=digest(base/'deferred.json')))


def export_scoped_rollup():
    m1=read(ROOT/'docs/experiments/engine-search-v1/e6-m1-summary.json')
    if m1['protocol_sha256']!=digest(RUNS/'e6-m1-v1/protocol.json') or m1['summary_sha256']!=digest(RUNS/'e6-m1-v1/summary.json'):raise ValueError('Archived M1 evidence changed')
    h0=export_main('H0');interface=read(ROOT/'docs/experiments/engine-search-v1/e6-interface-summary.json');external=export_deferred_external()
    out=dict(experiment_dates=dict(M1=m1['experiment_date'],H0=h0['experiment_date'],interface=interface['experiment_date']),update_date='2026-12-17',
             scope='main confirmation and engineering; external explicitly deferred by user',scope_complete=True,
             main=dict(M1=m1['summary'],H0=h0['summary']),external=external,engineering_pass=True,
             M1_improvement_confirmed=m1['summary']['ci95'][0]>.5,H0_improvement_confirmed=h0['summary']['ci95'][0]>.5,
             M1_noninferiority_5pp=m1['summary']['assessment']['noninferior_5pp'],H0_protection_pass=h0['summary']['ci95'][0]>.45,
             formal_promotion=False,decision='retain_simd_experimental; original formal default retained',
             primary_valid_games=384,primary_raw_games=m1['raw_games']+h0['raw_games'],
             used_compute_seconds=m1['used_seconds']+h0['used_seconds'],main_compute_budget_seconds=8400,external_compute_not_used=6000,
             evidence=[dict(path=str(path.relative_to(ROOT)),sha256=digest(path)) for path in (ROOT/'docs/experiments/engine-search-v1/e6-m1-summary.json',ROOT/'docs/experiments/engine-search-v1/e6-h0-summary.json',ROOT/'docs/experiments/engine-search-v1/e6-interface-summary.json',RUNS/'e6-external-v1/deferred.json')])
    (ROOT/'docs/experiments/engine-search-v1/e6-summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return out

if __name__=='__main__':
    import sys
    arg=sys.argv[1] if len(sys.argv)>1 else 'all'
    if arg=='all':outputs=[export_main('M1'),export_main('H0'),export_external(),export_interface()]
    elif arg=='scoped':print(json.dumps(export_scoped_rollup(),ensure_ascii=False));raise SystemExit(0)
    elif arg in ('M1','H0'):outputs=[export_main(arg)]
    elif arg=='external':outputs=[export_external()]
    elif arg=='interface':outputs=[export_interface()]
    else:raise SystemExit('all | scoped | M1 | H0 | external | interface')
    print(json.dumps([dict(revision=o['revision'],used_seconds=o.get('used_seconds')) for o in outputs]))
