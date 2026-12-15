"""Export compact E1b evidence and corrected-screen game CSV from completed runs."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERFORMANCE = ROOT/'artifacts/runs/engine-search/e1b-v1'
SCREEN = ROOT/'artifacts/runs/engine-search/e1b-screen-v2'


def read(path):
    return json.loads(path.read_text())


def main():
    performance = read(PERFORMANCE/'summary.json')
    manifest = read(PERFORMANCE/'protocol/manifest.json')
    screen = read(SCREEN/'summary.json')
    if read(SCREEN/'status.json')['state'] != 'completed' or screen['valid_games'] != 32:
        raise ValueError('corrected E1b screen is incomplete')
    compact = dict(experiment_date='2026-12-15', replication_date=read(SCREEN/'protocol.json')['experiment_date'],
                   revision=manifest['revision'], build=manifest['build'], models=manifest['models'],
                   roots=performance['roots'], stats=performance['stats'],
                   features={k:v for k,v in performance['features'].items() if k!='tactic_records'},
                   performance_sha256=sha256((PERFORMANCE/'summary.json').read_bytes()).hexdigest(),
                   screen_v2=screen, screen_v2_sha256=sha256((SCREEN/'summary.json').read_bytes()).hexdigest())
    old = read(PERFORMANCE/'screen/summary.json')
    compact['diagnostic_screen_v1'] = {k:old[k] for k in ('valid_games','score','ci95','wins','draws','losses')}
    compact['diagnostic_screen_v1']['limitation'] = 'Queued jobs could share a CPU; diagnosis only.'
    rows = []
    intervals = []
    for family in screen['accepted']:
        for swap in (0,1):
            path = SCREEN/f'game-{2*family+swap:03}.json'
            item = read(path); intervals.append(item['lane'])
            row = dict(id=item['id'], opening_seed=item['opening_seed'],
                       native_colour='black' if item['sides'][0]=='native' else 'white',
                       score_native=item['score_native'], terminal_reason=item['log']['result']['reason'],
                       actual_plies=len(item['turns']), cpu=item['lane']['cpu'],
                       trace_sha256=sha256(path.read_bytes()).hexdigest())
            for arm in ('native','lookup'):
                decisions = [d for d in item['turns'] if d['actor']==arm]
                row[arm+'_nodes'] = sum(d['result']['nodes'] for d in decisions)
                row[arm+'_seconds'] = sum(d['elapsed'] for d in decisions)
                row[arm+'_mean_depth'] = (sum(d['result']['completed_depth'] for d in decisions)/len(decisions)
                                          if decisions else None)
            rows.append(row)
    if len(rows)!=32 or sum(r['score_native'] for r in rows)/32!=screen['score']:
        raise ValueError('export score differs')
    compact['cpu_games'] = dict(Counter(str(x['cpu']) for x in intervals))
    with (SCREEN/'games.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,rows[0].keys());writer.writeheader();writer.writerows(rows)
    destination=ROOT/'docs/experiments/engine-search-v1/e1b-summary.json'
    destination.write_text(json.dumps(compact,ensure_ascii=False,indent=2,allow_nan=False)+chr(10))
    print(json.dumps(dict(summary=str(destination.relative_to(ROOT)),games=32,
                         bytes=destination.stat().st_size,score=screen['score'])))


if __name__=='__main__':
    main()
