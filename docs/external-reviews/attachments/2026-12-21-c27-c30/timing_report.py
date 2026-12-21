"""Read-only wall-time audit for C26 compact review or compatible C30 rows."""
import json, sys, heapq, statistics
from pathlib import Path

def dispatch(ts,w):
    heap=[0.0]*w
    for t in ts:heapq.heapreplace(heap,heap[0]+t)
    return max(heap)
def metrics(rows,total,w,b):
    ts=[float(r['seconds']) for r in rows]
    if not all(t>0 for t in ts) or total<=0:raise ValueError('invalid times')
    ds=[t for x,t in zip(rows,ts) if x['result']=='D']
    return dict(games=len(ts),wall_s=total,per_game_wall=total/len(ts),
                games_hour=3600*len(ts)/total,mean_game_s=statistics.mean(ts),
                sum_seconds_div_workers_wall=sum(ts)/w/total,
                draw_count=len(ds),draw_seconds_fraction=sum(ds)/sum(ts),
                simulated_barrier_s=sum(dispatch(ts[i:i+b],w) for i in range(0,len(ts),b)),
                simulated_rolling_s=dispatch(ts,w))
def report(root):
    if (root/'stage_times.json').is_file():
        cfg=json.loads((root/'stage_times.json').read_text())
    else:
        p=json.loads((root/'02-timing-evidence.json').read_text())['runs']['26']['phase_seconds']
        cfg={k:[p[k],8 if k=='external' else 10,224 if k=='external' else 64] for k in ('external','main','standard')}
    results={}
    for t in ('external','main','standard'):
        with (root/(t+'.jsonl')).open(encoding='utf8') as h:
            rows=[json.loads(s) for s in h]
        results[t]=metrics(rows,*cfg[t])
    return results
if __name__=='__main__':print(json.dumps(report(Path(sys.argv[1])),indent=2))
