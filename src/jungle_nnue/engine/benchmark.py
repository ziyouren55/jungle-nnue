"""Engine test boundary. Only complete iterations may supply a move."""
import math
from time import perf_counter

from .game import Game
from .optimized_search import ALGORITHM, search
from .rules import Move, adjudicate, legal_moves
from .search import MATE
from .search_experiment import line_audit
from .verification import independent_moves, independent_outcome, independent_play, replay


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect_state(p):
    state = p.to_dict()
    end = independent_outcome(state)
    actual = adjudicate(p)
    require((actual.to_dict() if actual else None) == end, 'verdict mismatch')
    moves = [tuple(m.to_list()) for m in legal_moves(p)]
    expected = [] if end else independent_moves(state)
    require(sorted(moves) == sorted(expected), 'legal set mismatch')
    return moves


def paths(game, depth):
    """Count terminal paths once, or one leaf at the horizon."""
    before = game.position
    moves = inspect_state(before)
    if not moves or depth == 0:
        return 1
    total = 0
    for move in moves:
        expected = independent_play(before.to_dict(), move)
        require(game.push(Move(*move)).to_dict() == expected, 'transition mismatch')
        total += paths(game, depth-1)
        game.pop()
        require(game.position == before, 'rollback mismatch')
    return total


def decide(p, model, limits, stop=None):
    start = perf_counter()
    result = search(p, model, cancel=stop, **limits).to_dict()
    return dict(result=result, elapsed=perf_counter()-start)


def audit(state, decision, limits, portable):
    r = decision['result']
    reason = r['stop_reason']
    depth = r['completed_depth']
    require(r['algorithm'] == ALGORITHM and r['den_extension_plies'] == 0, 'unknown engine')
    require(0 < depth <= limits.get('max_depth', 64), 'zero or invalid depth')
    require(0 < r['nodes'] <= limits.get('max_nodes', 2000000), 'node cap')
    require(0 <= r['seconds'] <= decision['elapsed'] < 30, 'watchdog')
    require(reason in ('time_budget','node_budget','max_depth','proven_win','proven_loss'), 'incomplete')
    if reason == 'time_budget':
        require('time_limit' in limits and r['seconds'] >= limits['time_limit'], 'unexpected timeout')
    if reason == 'node_budget':
        require(r['nodes'] == limits.get('max_nodes', 2000000), 'early node stop')
    if reason == 'max_depth':
        require(depth == limits.get('max_depth', 64), 'early depth stop')
    if reason.startswith('proven_'):
        sign = 1 if reason == 'proven_win' else -1
        require(sign*r['value'] == MATE-len(r['pv']), 'mate distance')
    require(len(r['iterations']) == depth, 'partial iteration')
    count = 0
    for i, it in enumerate(r['iterations'], 1):
        count += it['nodes']
        require(it['depth'] == i and it['nodes'] > 0 and
                it['cumulative_nodes'] == count <= r['nodes'], 'iteration accounting')
        require(it['pv'] and len(it['pv']) <= i and math.isfinite(it['value']), 'invalid PV')
        line_audit(state, dict(it, completed_depth=i), portable)
    require(all(r[k] == r['iterations'][-1][k] for k in ('value','pv','move')), 'unpublished move')
    return r


def signature(r):
    return {k:r[k] for k in ('completed_depth','value','move','pv','nodes','evaluations','stop_reason')}


def verify_game(item, opening, sides, limits, portable):
    require(item['sides'] == sides, 'colour assignment')
    log = item['log']
    states = replay(log)
    offset = len(opening['moves'])
    require(log['initial'] == opening['initial'] and log['moves'][:offset] == opening['moves']
            and states[offset] == opening['final'], 'opening mismatch')
    require(log['result'] is not None and len(item['turns']) == len(states)-1-offset, 'partial game')
    for i, decision in enumerate(item['turns'], offset):
        actor = sides[0 if states[i]['side']==1 else 1]
        require(decision['actor'] == actor, 'wrong player')
        result = audit(states[i], decision, limits, portable)
        require(result['move'] == log['moves'][i]['move'], 'played wrong move')
    winner = log['result']['winner']
    return .5 if not winner else float(sides[0 if winner == 1 else 1] == 'candidate')
