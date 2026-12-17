"""Dandelion D10 self-play draw diagnostic on eight distinct historical roots."""
from collections import Counter
from statistics import mean, median
import sys

from . import engine_v2_field as f
from .engine_v2_time import main, RUNS, read, require

BASE = RUNS/'v2-d10-self-v1'


def schedule():
    source = RUNS/'v2-vector-field-v1'
    book = read(source/'protocol.json')['openings']
    indices = read(source/'accepted.json')[:8]
    rows = [dict(index=i, opening=book[i], seats=['D10','D10'], opponent='D10',
                 visits_per_stage=10) for i in indices]
    require(len({f.fingerprint(r['opening']['log']['final']['board']) for r in rows})==8,
            'distinct opening boards required')
    return rows


def summarize(plan):
    rows, elapsed = [], []
    for i, entry in enumerate(plan):
        item = f.load(i)
        elapsed.extend(t['result']['seconds'] for t in item['turns'])
        off = len(entry['opening']['log']['moves'])
        states = f.replay(item['log'])[off:]
        keys = [(tuple(s['board']),s['side']) for s in states]
        counts = Counter(keys)
        rows.append(dict(id=i, opening=entry['index'], **item['outcome'],
                         final_ply=states[-1]['ply'], no_capture=states[-1]['no_capture'],
                         after_opening=len(states)-1, repeated=len(keys)-len(counts),
                         peak=max(counts.values()), unique_last_50=len(set(keys[-50:]))))
    return dict(black_draw_white=[sum(r['winner']==v for r in rows) for v in (1,0,-1)],
                reasons=dict(Counter(r['reason'] for r in rows)), games=rows,
                mean_ms=1000*mean(elapsed), median_ms=1000*median(elapsed))


if __name__=='__main__':
    main(sys.argv[1], base=BASE, make_plan=schedule, report=summarize, cpu_cores=(0,))
