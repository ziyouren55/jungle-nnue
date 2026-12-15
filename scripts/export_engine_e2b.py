"""Export small, hash-bound E2b evidence from a completed frozen run."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/runs/engine-search/e2b-v1'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def record(path, identity):
    item = read(path)
    body = {k: v for k, v in item.items() if k not in ('check', 'identity')}
    if item['identity'] != identity or item['check'] != sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest():
        raise ValueError('record identity or checksum differs: ' + str(path))
    return item


def cache_summary(identity):
    from statistics import median
    rows=[record(BASE/f'root-{i:03}.json',identity) for i in range(128)]
    result={}
    for profile in ('nodes960','depth3','ms100','ms350'):
        decisions=[d for r in rows for d in r['data'] if d['profile']==profile and d['arm']=='acc-native']
        counts=[d['result']['cache_stats'] for d in decisions]
        sums={key:sum(c[key] for c in counts) for key in counts[0]
              if key not in ('peak_frames','safe_columns','unsafe_columns','restored')}
        result[profile]=dict(count=len(counts), totals=sums,
            safe_columns=counts[0]['safe_columns'], unsafe_columns=counts[0]['unsafe_columns'],
            restored_searches=sum(c['restored']==1 for c in counts),
            median_copy_kib=median(c['copy_bytes']/1024 for c in counts),
            median_state_copy_kib=median(c['state_copy_bytes']/1024 for c in counts),
            max_peak_frames=max(c['peak_frames'] for c in counts),
            delta_view_fraction=sums['delta_views']/(sums['delta_views']+sums['full_views']),
            updated_scalars=sum(c['full_rows']*512+c['delta_rows']*c['safe_columns']+
                                c['unsafe_rows']*c['unsafe_columns'] for c in counts))
    return result


def main():
    protocol = read(BASE / 'protocol.json'); identity = digest(BASE / 'protocol.json')
    summary = record(BASE / 'summary.json', identity); status = read(BASE / 'status.json')
    if status['state'] != 'completed' or summary['status'] != 'completed' or summary['screen']['valid_games'] != 32:
        raise ValueError('E2b is incomplete')
    for i in range(128):
        if record(BASE / f'root-{i:03}.json', identity)['root'] != i:
            raise ValueError('wrong performance root')
    games, evidence = [], []
    for family in summary['screen']['accepted']:
        for swap in (0, 1):
            path = BASE / f'game-{2*family+swap:03}.json'
            game = record(path, identity); games.append(game)
            evidence.append(dict(id=game['id'], path=str(path.relative_to(ROOT)), sha256=digest(path)))
    with (BASE / 'games.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if (len(games) != 32 or len(rows) != 32 or {int(r['id']) for r in rows} != {g['id'] for g in games}
            or sum(float(r['score_native']) for r in rows) / 32 != summary['screen']['score']):
        raise ValueError('game CSV differs')
    by_id = {g['id']: g for g in games}
    for row in rows:
        game = by_id[int(row['id'])]
        expected = dict(id=game['id'], opening_family=game['opening_family'], opening_seed=game['opening_seed'],
                        native_colour='black' if game['sides'][0] == 'acc-native' else 'white',
                        winner=game['log']['result']['winner'], reason=game['log']['result']['reason'],
                        score_native=game['score_native'], plies=len(game['log']['moves']), cpu=game['lane']['cpu'])
        if row != {k: str(v) for k, v in expected.items()}:
            raise ValueError('game CSV row differs: ' + row['id'])
    workers = [record(p, identity) for p in sorted(BASE.glob('worker-*.json'))]
    profile=read(ROOT/'artifacts/runs/engine-search/e2b-profile-v1/summary.json')
    compact = dict(profile={k:v for k,v in profile.items() if k!='records'},
                   profile_sha256=digest(ROOT/'artifacts/runs/engine-search/e2b-profile-v1/summary.json'),
                   baseline_library=protocol['baseline_library'],
                   unsafe_columns=protocol['unsafe_columns'],
                   experiment_date=protocol['experiment_date'], revision=protocol['revision'],
                   build=protocol['build'], models=protocol['models'], roots=128, rules=summary['rules'],
                   tactics=summary['tactics'], max_score_error=summary['max_score_error'], stats=summary['stats'], cache_statistics=cache_summary(identity),
                   screen=summary['screen'], used_seconds=status['used']+protocol['profile_used_seconds'],
                   protocol_sha256=identity, result_sha256=digest(BASE / 'summary.json'),
                   csv_sha256=digest(BASE / 'games.csv'), game_evidence=evidence,
                   cpu_games=dict(Counter(str(g['lane']['cpu']) for g in games)),
                   worker_peak_mib=max(w['peak_kib'] for w in workers)/1024,
                   worker_load_seconds=[w['load_seconds'] for w in workers])
    destination = ROOT / 'docs/experiments/engine-search-v1/e2b-summary.json'
    destination.write_text(json.dumps(compact, ensure_ascii=False, indent=2, allow_nan=False) + chr(10))
    print(json.dumps(dict(summary=str(destination.relative_to(ROOT)), games=32, used_seconds=status['used']+protocol['profile_used_seconds'],
                         score=summary['screen']['score'], paired_ratio=summary['stats']['nodes960']['paired_median_ratio'])))


if __name__ == '__main__':
    main()
