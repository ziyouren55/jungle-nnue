"""Export compact hash-bound E4b exchange evidence after frozen independent verification."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/runs/engine-search/e4b-v1'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def record(path,identity):
    item=read(path); body={k:v for k,v in item.items() if k not in ('identity','check')}
    if item['identity']!=identity or item['check']!=sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest():
        raise ValueError('E4b exchange record identity/checksum differs: '+str(path))
    return item


def evidence(path,item,**extra):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path),**extra)


def main():
    protocol=read(BASE/'protocol.json'); identity=digest(BASE/'protocol.json')
    summary=record(BASE/'summary.json',identity); status=read(BASE/'status.json')
    if status['state']!='completed' or summary['status'] not in ('completed','preflight_screen_failed') or (BASE/'failure.json').exists():
        raise ValueError('E4b exchange is not a completed technical run')
    rules=record(BASE/'rules.json',identity); performance=record(BASE/'performance.json',identity)
    if performance['stats']!=summary['stats'] or protocol['primary_profile']!='depth3':
        raise ValueError('E4b exchange primary performance differs')
    expected={(rep,profile,arm) for rep in range(3) for profile in ('nodes960','depth3','ms100','ms350')
              for arm in ('direct_den-parent','exchange-native')}
    root_evidence=[]; same_three_ratios=[]; earlier_proofs=[]
    for index in range(128):
        path=BASE/f'root-{index:03}.json'; item=record(path,identity)
        if item['root']!=index or len(item['data'])!=24 or {(d['rep'],d['profile'],d['arm']) for d in item['data']}!=expected:
            raise ValueError('E4b exchange root coverage differs')
        root_evidence.append(evidence(path,item,root=index))
        depth={arm:[d for d in item['data'] if d['arm']==arm and d['profile']=='depth3']
               for arm in ('direct_den-parent','exchange-native')}
        if all(d['result']['completed_depth']==3 for data in depth.values() for d in data):
            same_three_ratios.append(median(d['elapsed'] for d in depth['exchange-native'])/
                                     median(d['elapsed'] for d in depth['direct_den-parent']))
        a,b=[next(d['result'] for d in depth[arm] if d['rep']==0) for arm in ('direct_den-parent','exchange-native')]
        if b['completed_depth']<a['completed_depth'] and b['stop_reason'].startswith('proven_'):
            earlier_proofs.append(dict(root=index,parent_depth=a['completed_depth'],candidate_depth=b['completed_depth'],
                                       reason=b['stop_reason'],value=b['value'],pv_plies=b['pv_plies']))
    raw_paths=sorted(BASE.glob('game-*.json')); raw=[record(p,identity) for p in raw_paths]
    game_evidence=[]; by_colour={}; screen=summary.get('screen')
    if summary['status']=='completed':
        accepted=screen['accepted']; rejected=screen['rejected']; families=accepted+rejected
        if len(accepted)!=16 or len(set(families))!=len(families) or sorted(families)!=list(range(max(families)+1)):
            raise ValueError('E4b exchange opening prefix differs')
        if {g['id'] for g in raw}!={2*f+swap for f in families for swap in (0,1)}:
            raise ValueError('E4b exchange raw game coverage differs')
        games=[g for g in raw if g['opening_family'] in accepted]
        if len(games)!=32 or sum(g['score_native'] for g in games)/32!=screen['score']:
            raise ValueError('E4b exchange game score differs')
        with (BASE/'games.csv').open() as stream: rows=list(csv.DictReader(stream))
        by_id={g['id']:g for g in games}
        if len(rows)!=32 or {int(r['id']) for r in rows}!=set(by_id):
            raise ValueError('E4b exchange CSV coverage differs')
        for row in rows:
            g=by_id[int(row['id'])]
            values=dict(id=g['id'],opening_family=g['opening_family'],opening_seed=g['opening_seed'],
                        native_colour='black' if g['sides'][0]=='exchange-native' else 'white',
                        winner=g['log']['result']['winner'],reason=g['log']['result']['reason'],
                        score_native=g['score_native'],plies=len(g['log']['moves']),cpu=g['lane']['cpu'])
            if row!={k:str(v) for k,v in values.items()}: raise ValueError('E4b exchange CSV row differs')
        if any(screen[key]!=sum(g['score_native']==score for g in games) for key,score in (('wins',1),('draws',.5),('losses',0))):
            raise ValueError('E4b exchange win/draw/loss totals differ')
        for colour in ('black','white'):
            scores=[float(r['score_native']) for r in rows if r['native_colour']==colour]
            by_colour[colour]=dict(games=len(scores),wins=scores.count(1),draws=scores.count(.5),
                                  losses=scores.count(0),score=sum(scores)/len(scores))
            if len(scores)!=16 or by_colour[colour]['score']!=screen['by_colour'][colour]:
                raise ValueError('E4b exchange colour score differs')
        for path,g in zip(raw_paths,raw):
            game_evidence.append(evidence(path,g,id=g['id'],included=g['opening_family'] in accepted))
    elif raw or screen is not None or summary['stats']['speed_screen']:
        raise ValueError('speed-failed E4b exchange unexpectedly contains a screen')
    verify_path=BASE/'verify.log'
    expected_verify=f"verified E4b exchange: {summary['status']} 128 roots, {len(raw)} raw games"
    if verify_path.read_text().strip()!=expected_verify: raise ValueError('E4b exchange independent verification differs')
    tactics=rules['results']['tactics']
    cases=read(ROOT/'artifacts/runs/engine-search/e0-v1/cases.json')['tactics']; differences=[]
    for row in tactics['one_ply']:
        a,b=[d['result'] for d in row['data']]; case=cases[row['index']]
        old,new=a['move'] in case['answers'],b['move'] in case['answers']
        if old!=new:
            differences.append(dict(model=row['model'],index=row['index'],case=case['id'],parent=a['move'],candidate=b['move'],
                                    parent_hit=old,candidate_hit=new,parent_value=a['value'],candidate_value=b['value']))
    compact=dict(experiment_date=protocol['experiment_date'],revision=protocol['revision'],status=summary['status'],
                 primary_profile='depth3',models=protocol['models'],library=protocol['library'],
                 baseline_library=protocol['baseline_library'],build=protocol['build'],history=protocol['history'],direct_den=protocol['direct_den'],gate=protocol['gate'],
                 unsafe_columns=protocol['unsafe_columns'],rules=summary['rules'],stats=summary['stats'],
                 tactics={k:v for k,v in tactics.items() if k not in ('records','off_controls','one_ply')},
                 tactical_positions=len(tactics['records']),one_ply_positions=len(tactics['one_ply']),node_off_controls=len(tactics['off_controls']),
                 depth_off_controls=128,screen=screen,by_colour_counts=by_colour,raw_games=len(raw),technical_failures=0,
                 used_seconds=status['used'],protocol_sha256=identity,result_sha256=digest(BASE/'summary.json'),
                 rules_sha256=digest(BASE/'rules.json'),performance_sha256=digest(BASE/'performance.json'),
                 csv_sha256=digest(BASE/'games.csv') if screen else None,
                 verification=dict(command='bash scripts/engine_e4b.sh verify',path=str(verify_path.relative_to(ROOT)),
                                   sha256=digest(verify_path),result=expected_verify),
                 root_evidence=root_evidence,game_evidence=game_evidence,
                 cpu_games=dict(Counter(str(g['lane']['cpu']) for g in raw)))
    compact['exchange']=protocol['exchange']
    compact.update(one_ply_differences=differences,earlier_proofs=earlier_proofs,
                   game_decisions=sum(len(g['turns']) for g in raw),
                   final_pv_steps=sum(len(t['result']['pv']) for g in raw for t in g['turns']),
                   iteration_pv_steps=sum(len(it['pv']) for g in raw for t in g['turns'] for it in t['result']['iterations']),
                   same_completed_three=dict(roots=len(same_three_ratios),paired_median_ratio=median(same_three_ratios) if same_three_ratios else None,
                                             interpretation='post-hoc diagnostic only; not the frozen gate'),
                   decision='retain_experimental' if screen is not None and screen['score']>=.5 else 'retain_parent')
    diagnostics={}
    for arm in ('direct_den-parent','exchange-native'):
        decisions=[t['result'] for g in raw if screen is not None and g['opening_family'] in screen['accepted'] for t in g['turns'] if t['arm']==arm]
        nonterminal=[r for r in decisions if abs(r['value'])<9000]
        diagnostics[arm]=dict(decisions=len(decisions),depth64=sum(r['completed_depth']==64 for r in decisions),
                              terminal_score=sum(abs(r['value'])>=9000 for r in decisions),
                              nonterminal_score_mean_depth=sum(r['completed_depth'] for r in nonterminal)/len(nonterminal) if nonterminal else None)
    compact['game_search_diagnostics']=dict(scope='accepted game families only',arms=diagnostics)
    destination=ROOT/'docs/experiments/engine-search-v1/e4b-summary.json'
    destination.write_text(json.dumps(compact,ensure_ascii=False,indent=2,allow_nan=False)+chr(10))
    primary=summary['stats']['depth3']
    print(json.dumps(dict(status=summary['status'],primary_ratio=primary['paired_median_ratio'],
                         p95_ratio=primary['p95_ratio'],screen=screen,used_seconds=status['used']),ensure_ascii=False))


if __name__=='__main__':main()
