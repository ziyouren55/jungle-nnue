"""Misty 5M vs M1 and D10, with a second, time-matched D10 control."""
from statistics import mean, median
import sys

from . import engine_v2_field as f
from .engine_v2_time import main, RUNS, read, require

BASE = RUNS/'v2-misty5-v1'
GROUPS = ('M1-even', 'D10-full', 'D10-even')


def schedule():
    folder = RUNS/'v2-vector-field-v1'
    book = read(folder/'protocol.json')['openings']
    rows = []
    for j, index in enumerate(read(folder/'accepted.json')[:4]):
        for side in (1,-1):
            for group in GROUPS:
                opponent = 'new' if group=='M1-even' else 'D10'
                seats = ['misty', opponent]
                rows.append(dict(group=group, index=index, opening=book[index], opponent=opponent,
                                 side=side, seats=seats if side==1 else seats[::-1]))
    require(len(rows)==24, 'four opening pairs required')
    return rows


def seconds(turn):
    return turn.get('elapsed', turn['result']['seconds'])


def clock(row, actor, turns):
    # Match the opponent's accumulated wall time. If moving first, carry a
    # one-move allowance using the observed mean (initially the pilot estimate).
    group = row['group']
    if actor=='misty' and group!='D10-even':
        return dict(depth=24, movetime=30000, nodes=5_000_000)
    other = [seconds(t) for t in turns if t['actor']!=actor]
    own = [seconds(t) for t in turns if t['actor']==actor]
    initial = 1.9 if actor=='new' else .2
    allowance = (mean(other) if other else initial) if len(own)==len(other) else 0.
    ms = max(50,min(10000,round(1000*(sum(other)+allowance-sum(own)))))
    if actor=='new':
        return dict(time_limit=ms/1000, max_nodes=20_000_000)
    require(actor=='misty' and group=='D10-even', 'invalid actor')
    return dict(depth=24, movetime=ms, nodes=5_000_000)


def summarize(plan):
    result = {}
    for group in GROUPS:
        games, records = [], []
        for i, row in enumerate(plan):
            if row['group']!=group:
                continue
            item = f.load(i)
            records.extend(item['turns'])
            games.append(dict(id=i, opening=row['index'], side=row['side'],
                              value=item['outcome']['winner']*row['side'], reason=item['outcome']['reason'],
                              wall={a:sum(seconds(t) for t in item['turns'] if t['actor']==a)
                                    for a in row['seats']}))
        stats = {}
        for actor in sorted({t['actor'] for t in records}):
            moves = [t for t in records if t['actor']==actor]
            times = [seconds(t) for t in moves]
            stats[actor] = dict(count=len(times), mean_ms=1000*mean(times),
                                median_ms=1000*median(times), total=sum(times))
            if actor!='D10':
                stats[actor].update(nodes=mean(t['result']['nodes'] for t in moves),
                                    depth=mean(t['result']['completed_depth'] for t in moves))
            if actor=='misty':
                stats[actor]['full'] = sum(t['result']['nodes']>=5000000 for t in moves)
        w,d,l = [sum(g['value']==v for g in games) for v in (1,0,-1)]
        require(w+d+l==8, 'incomplete pair')
        result[group] = dict(misty_wdl=[w,d,l], score=(w+d/2)/8, stats=stats, games=games)
    return result


if __name__=='__main__':
    main(sys.argv[1], base=BASE, make_plan=schedule, report=summarize, clock=clock,
         cpu_cores=tuple(range(0,16,2)), gpu_cores=(16,18,20,22))
