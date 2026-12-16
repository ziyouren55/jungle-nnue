"""Read-only V2 field replay. Run from the project root with PYTHONPATH=src."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from jungle_nnue.engine.verification import replay, independent_moves
from jungle_nnue.engine.rules import Position
from jungle_nnue.restart_matches import _family


def c12():
    pools = json.loads(Path('artifacts/runs/rl-c12/20261214-v1/P3.done.json').read_text())['pools']
    result = {}
    for name,ref in pools.items():
        data = Path(ref['path']).read_bytes()
        assert sha256(data).hexdigest()==ref['sha256']
        rows = [json.loads(line) for line in data.splitlines()]
        assert all(r['family']==_family(Position.from_dict(r['state'])) for r in rows)
        result[name] = dict(n=len(rows),unique=len({r['family'] for r in rows}),
                            games=len({r['path'] for r in rows}),
                            wld=[sum(r['mc'][i] for r in rows) for i in range(3)])
    return result


def diagnose(record, off):
    states = replay(record['log'])
    assert not record['resign'] and len(states) == off+len(record['turns'])+1
    result = {}
    for actor in ('M1','H0'):
        if actor not in record['sides']:
            continue
        c = Counter()
        seen, families = set(), set()
        last = []
        tail = []
        for j,turn in enumerate(record['turns'],off):
            if turn['actor'] != actor:
                continue
            state = states[j]
            board = tuple(state['board'])
            r = turn['result']
            c['turns'] += 1
            c['repeat'] += board in seen
            seen.add(board)
            families.add(_family(Position.from_dict(state)))
            c['nodes'] += r['nodes']
            den = 3 if state['side']==1 else 59
            moves = independent_moves(state)
            c['can_enter'] += any(t==den for _,t in moves)
            c['can_capture'] += any(board[t]!=0 for _,t in moves)
            c['entered'] += r['move'][1]==den
            c['captured'] += board[r['move'][1]]!=0
            c['adjacent_threat'] += any(t==62-den for _,t in independent_moves(dict(state,side=-state['side'])))
            short = [it for it in r['iterations'] if it['cumulative_nodes']<=768]
            if short:
                c['covered'] += 1
                c['changed'] += short[-1]['move']!=r['move']
                c['depth768'] += short[-1]['depth']
                c['depth'] += r['completed_depth']
            last.append((board,tuple(r['move'])))
            tail.append(dict(ply=j,move=r['move'],value=r['value'],pieces=sum(bool(x) for x in board)))
        c['families'] = len(families)
        c['tail_unique'] = len({b for b,m in last[-20:]})
        c['tail_n'] = len(last[-20:])
        c['tail_repeat4'] = sum(b==last[i-2][0] for i,(b,m) in enumerate(last) if i>=max(2,len(last)-20))
        c['tail_move_n'] = len({m for b,m in last[-20:]})
        c['end_pieces'] = tail[-1]['pieces']
        c['tail_capture_options'] = sum(any(states[t['ply']]['board'][dst]
            for _,dst in independent_moves(states[t['ply']])) for t in tail[-20:])
        result[actor] = dict(c)
    return result


def main():
    base = Path('artifacts/runs/engine-search/v2-field-v1')
    summary = json.loads(Path('docs/experiments/engine-search-v1/v2-field-summary.json').read_text())
    protocol = json.loads((base/'protocol.json').read_text())
    rows,lines = [],{}
    for g in summary['games']:
        i = g['id']
        data = json.loads((base/f'game-{i:03}.json').read_bytes())['data']
        assert sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()==g['sha256']
        op = protocol['openings'][g['family']]['log']['moves']
        assert data['log']['moves'][:len(op)]==op
        lines[i] = [m['move'] for m in data['log']['moves'][len(op):]]
        rows.append(dict(id=i,family=g['family'],pair=g['pair'],side=g['side'],score=g['score'],
                         reason=data['outcome']['reason'],players=diagnose(data,len(op))))
    pairs = []
    for m in rows:
        if m['pair']!='M1-D10':
            continue
        h = next(x for x in rows if x['pair']=='H0-D10' and
                 (x['family'],x['side'])==(m['family'],m['side']))
        a,b = lines[m['id']],lines[h['id']]
        diff = next((j for j,(u,v) in enumerate(zip(a,b)) if u!=v),None)
        pairs.append(dict(family=m['family'],side=m['side'],m=m['id'],h=h['id'],
                          delta=m['score']-h['score'],first_diff=diff,
                          student_first=diff is not None and (1 if diff%2==0 else -1)==m['side']))
    def totals(group):
        out = Counter()
        for row in group:
            for counts in row['players'].values():
                out.update(counts)
        return dict(out)

    by_id = {x['id']:x for x in rows}
    improved = [x for x in pairs if x['delta']>0]
    for p in pairs:
        for arm in ('m','h'):
            row = by_id[p[arm]]
            p[arm+'_reason'] = row['reason']
            p[arm+'_metrics'] = next(iter(row['players'].values()))
    out = dict(identity=summary['identity'],c12=c12(),all_students=totals(rows),
               head_to_head=totals(r for r in rows if r['pair']=='M1-H0'),
               gains_m1=totals(by_id[p['m']] for p in improved),
               gains_h0=totals(by_id[p['h']] for p in improved),
               m1_draws=totals(r for r in rows if r['pair']=='M1-D10' and r['score']==.5),
               pairs=pairs)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
