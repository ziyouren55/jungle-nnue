"""C22 decision and paired metrics. Only past moves and root searches enter select()."""
from collections import Counter
import random

from .engine.rules import Move, adjudicate, legal_moves, play

SEED = 20261222


def trigger(game, side):
    streak = 0
    for i, p in enumerate(game.positions[20:-1], 20):
        prev = game.positions[i-4]
        streak = streak+1 if (p.board, p.side) == (prev.board, prev.side) else 0
        if (streak >= 20 and p.side == side and min(400-i, 200-p.no_capture) >= 40
                and len(legal_moves(p)) >= 2):
            return i


def unsafe(q):
    return [m.to_list() for m in legal_moves(q)
            if (end := adjudicate(play(q, m))) and end.winner == q.side]


def select(game, r):
    p = game.position
    if adjudicate(p):
        raise ValueError('terminal root')
    a = r['A']
    rows = r['rows']
    d = r['depth']
    moves = {f'S{i}': x['move'] for i,x in enumerate(rows[:5],1) if d}
    moves.update(A=a, G=a, U=next((m for m in list(moves.values())[:3] if m != a), None))
    flags = []
    anomaly = any(m.to_list()!=a and (z:=adjudicate(play(p,m))) and z.winner==p.side
                  for m in legal_moves(p) if m.target in (3,59))
    result = dict(moves=moves, flags=flags, anomaly=anomaly, ranked=False)
    if anomaly:
        return dict(result, reason='den')
    if a != game.moves[-4].to_list():
        return dict(result, reason='left')
    if r['normal']['value'] > 9000:
        return dict(result, reason='won')
    result['ranked'] = True
    if d < 4:
        return dict(result, reason='shallow')
    def values(x):
        v = [x['layers'].get(str(k)) for k in (d,d-2)]
        if x['bound'] == 'exact' and all(t is not None and abs(t)<=1 for t in v):
            return v
    base = values(next(x for x in rows if x['move']==a))
    if not base:
        return dict(result, reason='base_special')
    for x in rows[:3]:
        m = x['move']
        if m == a:
            continue
        f = dict(move=m, reason='special')
        flags.append(f)
        scores = values(x)
        if not scores:
            continue
        f['delta'] = [v-w for v,w in zip(scores,base)]
        if min(f['delta']) <= 1e-9:
            f['reason'] = 'margin'
            continue
        q = play(p,Move(*m))
        f['danger'] = unsafe(q)
        f['captures'] = [b.to_list() for b in legal_moves(q) if q.board[b.target]]
        if adjudicate(q) or f['danger']:
            f['reason'] = 'terminal' if adjudicate(q) else 'danger'
            continue
        moves['G'] = m
        f['reason'] = 'chosen'
        return dict(result, reason='switch')
    return dict(result, reason='filtered')


def paired(rows, a, b):
    pairs = [(x[a],x[b]) for x in rows if x.get(a)!=None and x.get(b)!=None]
    n = len(pairs)
    names = {1:'W', 0:'D', -1:'L'}
    t = Counter(names[x]+names[y] for x,y in pairs)
    ds = [(y-x)/2 for x,y in pairs]
    total = t['LW']-t['WL']+0.5*(t['DW']+t['LD']-t['WD']-t['DL'])
    if total != sum(ds):
        raise ValueError('transitions')
    ci = None
    if n and (a,b)==('A','G'):
        rng = random.Random(SEED)
        xs = sorted(sum(rng.choices(ds,k=n))/n for _ in range(10000))
        ci = [xs[249], xs[9749]]
    return dict(pair=a+b, n=n, delta=total, mean=total/n if n else None, ci=ci,
                **{x+y:t[x+y] for x in 'WDL' for y in 'WDL'})
