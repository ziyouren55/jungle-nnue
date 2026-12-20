"""Exact unmirrored board repetitions, never used for adjudication."""
from collections import Counter,defaultdict
from jungle_nnue.c23.logic import Game,Move,initial_position,adjudicate,outcome,need
from jungle_nnue.captures import DENS


def decode(s):
    return [[ord(a)-33,ord(b)-33] for a,b in zip(s[::2],s[1::2],strict=True)]


def game(x):
    g=Game(initial_position())
    for xy in decode(x['moves']):
        g.push(Move(*xy))
    end=adjudicate(g.position)
    need(end and end.to_dict()==x['end'] and outcome(end.winner,x['side'])==x['result'],'end')
    return g


def loops(g):
    keys=[(p.board,p.side) for p in g.positions]
    first=longest=None
    for period in range(2,25,2):
        span=0
        for i in range(16+period,len(keys)):
            span=span+1 if keys[i]==keys[i-period] else 0
            length=span+period-1
            if length>=period*3:
                cur=dict(start=i-length,stop=i,length=length,period=period)
                if not first or cur['start']<first['start'] or (cur['start']==first['start'] and period==first['period']):
                    first=cur
                if not longest or length>longest['length']:
                    longest=cur
    return first,longest


def describe(p,side):
    def info(s):
        den=DENS[-s]
        ds=[abs(i%7-den%7)+abs(i//7-den//7) for i,v in enumerate(p.board) if s*v>0]
        return dict(nearest=min(ds,default=None),near=sum(d<=2 for d in ds))
    return dict(board=list(p.board),turn=p.side,us=info(side),them=info(-side))


def diagnose(rows):
    summary=defaultdict(Counter)
    pairs=defaultdict(dict)
    records=[]
    for x in rows:
        arm=x['pair'].split('-')[0]
        c=summary[arm]
        g=game(x)
        first,longest=loops(g)
        c['total']+=1
        y=x['result']
        c[y]+=1
        info=None
        if first:
            c[y+'_loops']+=1
            c[y+'_long']+=int(longest['length']>=60)
            info=describe(g.positions[first['start']],x['side'])
            category=['neither','us','them','both'][int(info['us']['near']>0)+2*int(info['them']['near']>0)]
            c[y+'_'+category]+=1
        item=dict(key=x['key'],first=first,longest=longest,position=info)
        records.append(item)
        if arm in ['A','B']:
            pairs[int(x['family']),x['seed'],x['side']][arm]=dict(**x,loop=item)
    cases={k:[] for k in ('DW','DL','LD','WD')}
    for key,arms in sorted(pairs.items()):
        a,b=arms['A'],arms['B']
        label=a['result']+b['result']
        if label not in cases or len(cases[label])>=3:
            continue
        idx=next(i for i,(u,v) in enumerate(zip(decode(a['moves']),decode(b['moves']))) if u!=v)
        for x in [a,b]:
            f=x['loop']['first']
            x['phase']='none' if not f else 'before' if idx<f['start'] else 'during' if idx<f['stop'] else 'after'
        cases[label].append(dict(family_seed_side=key,diverging_ply=idx+1,
                                 position=describe(game(a).positions[idx],a['side']),A=a,B=b))
    rates={}
    for arm,c in summary.items():
        rates[arm]={y:{k:c[y+'_'+k]/c[y] if c[y] else None for k in ('loops','long')} for y in 'WDL'}
        rates[arm]['long_draws_all']=c['D_long']/c['total']
    return dict(counts={a:dict(c) for a,c in summary.items()},rates=rates,cases=cases),records
