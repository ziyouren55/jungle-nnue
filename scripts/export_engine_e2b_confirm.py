"""Export hash-bound evidence for the independent 192-game confirmation."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/runs/engine-search/e2b-confirm-v1'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def record(path, identity):
    item = read(path)
    body = {k: v for k, v in item.items() if k not in ('identity', 'check')}
    check = sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if item['identity'] != identity or item['check'] != check:
        raise ValueError('confirmation record identity/checksum differs: ' + str(path))
    return item


def score_counts(rows):
    scores = [float(row['score_native']) for row in rows]
    if not scores or any(score not in (0, .5, 1) for score in scores):
        raise ValueError('invalid confirmation CSV scores')
    return dict(games=len(scores),wins=scores.count(1),draws=scores.count(.5),
                losses=scores.count(0),score=sum(scores)/len(scores))


def main():
    protocol=read(BASE/'protocol.json'); identity=digest(BASE/'protocol.json')
    summary=record(BASE/'summary.json',identity); status=read(BASE/'status.json')
    if status['state']!='completed' or summary['valid_games']!=192 or summary['pilot_in_primary'] is not False:
        raise ValueError('independent confirmation incomplete')
    records=[]; evidence=[]; excluded_evidence=[]
    families = summary['accepted'] + summary['rejected']
    if (len(summary['accepted']) != 96 or len(set(families)) != len(families)
            or sorted(families) != list(range(max(families) + 1))):
        raise ValueError('confirmation family coverage differs')
    for family in families:
        for swap in (0,1):
            path=BASE/f'game-{2*family+swap:03}.json'
            item=record(path,identity)
            if item['id'] != 2*family+swap or item['opening_family'] != family:
                raise ValueError('confirmation game identity differs')
            ref = dict(id=item['id'],path=str(path.relative_to(ROOT)),sha256=digest(path))
            if family in summary['accepted']:
                if item['overlap']:
                    raise ValueError('accepted confirmation game overlaps history')
                records.append(item); evidence.append(ref)
            else:
                excluded_evidence.append(ref)
    raw_paths = list(BASE.glob('game-*.json'))
    if {p.name for p in raw_paths} != {f"game-{r['id']:03}.json" for r in evidence + excluded_evidence}:
        raise ValueError('unaccounted raw confirmation games')
    if (BASE/'failure.json').exists() or status['progress']['raw_games'] != len(raw_paths):
        raise ValueError('confirmation failure or raw count differs')
    if len(records)!=192 or sum(r['score_native'] for r in records)/192!=summary['score']:
        raise ValueError('confirmation scoring differs')
    with (BASE/'games.csv').open() as stream: rows=list(csv.DictReader(stream))
    if len(rows)!=192 or {int(r['id']) for r in rows}!={r['id'] for r in records}:
        raise ValueError('confirmation CSV coverage differs')
    by_id={r['id']:r for r in records}
    for row in rows:
        item=by_id[int(row['id'])]
        expected=dict(id=item['id'],opening_family=item['opening_family'],opening_seed=item['opening_seed'],
                      native_colour='black' if item['sides'][0]=='acc-native' else 'white',winner=item['log']['result']['winner'],
                      reason=item['log']['result']['reason'],score_native=item['score_native'],
                      plies=len(item['log']['moves']),cpu=item['lane']['cpu'])
        if row!={k:str(v) for k,v in expected.items()}: raise ValueError('confirmation CSV row differs')
    counts = score_counts(rows)
    if any(counts[key] != summary[key] for key in ('wins','draws','losses','score')):
        raise ValueError('confirmation CSV aggregate differs')
    by_colour_counts = {colour: score_counts([r for r in rows if r['native_colour']==colour])
                        for colour in ('black','white')}
    if any(v['games'] != 96 or v['score'] != summary['by_colour'][c] for c,v in by_colour_counts.items()):
        raise ValueError('confirmation CSV colour aggregate differs')
    family_scores = []
    for family in summary['accepted']:
        pair = [r for r in rows if int(r['opening_family'])==family]
        if len(pair) != 2 or {r['native_colour'] for r in pair} != {'black','white'}:
            raise ValueError('confirmation CSV pair differs')
        family_scores.append(str(sum(float(r['score_native']) for r in pair)/2))
    verify_path = BASE/'verify.log'
    expected = f'verified independent E2b confirmation: 192 valid games, {len(raw_paths)} raw games'
    if verify_path.read_text().strip() != expected:
        raise ValueError('independent verification log differs')
    parent_path = ROOT/'artifacts/runs/engine-search/e2b-v1/summary.json'
    parent=read(parent_path)['screen']
    adapter_path = ROOT/'scripts/verify_engine_e2b_confirm.py'
    entrypoint_path = ROOT/'scripts/engine_e2b_confirm.sh'
    verification_revision = subprocess.check_output(
        ['git','log','-1','--format=%H','--','scripts/verify_engine_e2b_confirm.py'],cwd=ROOT,text=True).strip()
    original_error_path = BASE/'verify-original-metadata-error.log'
    original_attempt = dict(path=str(original_error_path.relative_to(ROOT)),sha256=digest(original_error_path),
                            reason='Envelope identity/check compared against statistical payload.')
    compact=dict(experiment_date=protocol['experiment_date'],revision=protocol['revision'],
                 models=protocol['models'],library=protocol['library'],baseline_library=protocol['baseline_library'],
                 unsafe_columns=protocol['unsafe_columns'],primary={k:v for k,v in summary.items() if k not in ('identity','check')},
                 pilot={k:parent[k] for k in ('valid_games','wins','draws','losses','score','ci95')},
                 pilot_result_sha256=digest(parent_path),
                 used_seconds=status['used'],raw_games=len(raw_paths),technical_failures=0,
                 protocol_sha256=identity,result_sha256=digest(BASE/'summary.json'),csv_sha256=digest(BASE/'games.csv'),
                 status_sha256=digest(BASE/'status.json'),
                 verification=dict(command='bash scripts/engine_e2b_confirm.sh verify',
                                   path=str(verify_path.relative_to(ROOT)),sha256=digest(verify_path),result=expected,
                                   revision=verification_revision,
                                   adapter=dict(path=str(adapter_path.relative_to(ROOT)),sha256=digest(adapter_path)),
                                   entrypoint=dict(path=str(entrypoint_path.relative_to(ROOT)),sha256=digest(entrypoint_path)),
                                   original_attempt=original_attempt),
                 game_evidence=evidence,excluded_game_evidence=excluded_evidence,
                 by_colour_counts=by_colour_counts,family_score_histogram=dict(Counter(family_scores)),
                 cpu_games=dict(Counter(str(r['lane']['cpu']) for r in records)))
    destination=ROOT/'docs/experiments/engine-search-v1/e2b-confirm-summary.json'
    destination.write_text(json.dumps(compact,ensure_ascii=False,indent=2,allow_nan=False)+chr(10))
    print(json.dumps(dict(summary=str(destination.relative_to(ROOT)),valid_games=192,score=summary['score'],
                         ci95=summary['ci95'],assessment=summary['assessment'],used_seconds=status['used'])))


if __name__=='__main__':main()
