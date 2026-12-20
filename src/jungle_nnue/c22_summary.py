"""Pure C22 aggregate tables, also used in offline audit."""
from collections import Counter
from .c22_policy import paired


def summary(rows, total, triggered):
    pairs=[x for x in rows if 'G' in x and 'A' in x]
    complete=len(pairs)
    missing=triggered-complete
    by_pair=[paired(rows,a,b) for a,b in ('AG','AU','AB','BG')]
    delta=by_pair[0]['delta']
    return dict(total=total,triggered=triggered,complete=complete,missing=missing,
                switches=sum(x['changed'] for x in pairs),transitions=by_pair,
                per100=100*delta/total if total and not missing else None,
                bounds100=[100*(delta+v)/total for v in (-missing,missing)] if total else None,
                scores={a:[sum(x.get(a)==v for x in rows) for v in (1,0,-1)] for a in 'AGUB'},
                reasons=dict(Counter(x['reason'] for x in rows)),
                depths=dict(Counter(str(x['depth']) for x in rows)))
