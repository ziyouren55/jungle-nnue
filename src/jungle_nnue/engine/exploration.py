"""C14 near-score policy, independent of model loading and game storage."""
import random

from .native_direct_den import direct_threat
from .rules import Move, adjudicate, play as child, legal_moves


def near_move(p, r, base_seed, i, j, probe):
    best = r['move']
    if (j>=24 or r['completed_depth']<3 or abs(r['value'])>=1 or direct_threat(p.to_dict())):
        return best,{}
    alt = next((it['move'] for it in reversed(r['iterations'][:-1]) if it['move']!=best),None)
    if alt is None or p.board[alt[1]]:
        return best,{}
    a,b = (child(p,Move(*m)) for m in (best,alt))
    if (adjudicate(a) or adjudicate(b) or direct_threat(b.to_dict())
            or any(m.target==alt[1] for m in legal_moves(b))):
        return best,{}
    depth = r['completed_depth']-1
    limits = dict(max_depth=depth,max_nodes=8192)
    probes = [probe(pos, limits, k)
              for k,pos in enumerate((a,b))]
    eligible = all(x['result']['completed_depth']==depth and abs(x['result']['value'])<1
                   for x in probes)
    gap = abs(probes[0]['result']['value']-probes[1]['result']['value'])
    probability = .25 if eligible and gap<=.05 else 0.
    seed = base_seed+1000*i+j
    take = random.Random(seed).random()<probability
    return (alt if take else best),dict(alt=alt,probes=probes,probability=probability,
                                       seed=seed,gap=gap,take=take)
