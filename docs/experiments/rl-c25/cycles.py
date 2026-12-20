"""Post hoc exact board-and-turn loops after 16 opening plies."""
import sys
import json
from pathlib import Path
from collections import Counter
sys.path.insert(0,'C25')
from jungle_nnue.c23.logic import Game, Move, initial_position

def scan(text):
    g=Game(initial_position())
    keys=[(g.position.board,g.position.side)]
    for a,b in zip(text[::2],text[1::2],strict=True):
        g.push(Move(ord(a)-33,ord(b)-33))
        keys.append((g.position.board,g.position.side))
    best=None
    for period in range(2,25,2):
        span=0
        for i in range(16+period,len(keys)):
            span=span+1 if keys[i]==keys[i-period] else 0
            length=span+period-1
            if length>=3*period and (best is None or length>best['length']):
                best=dict(period=period,length=length,start=i-length,stop=i)
    return best

for folder in ('C24','C25'):
    cases=[]
    tally={}
    for line in (Path(folder)/'external.jsonl').read_text().splitlines():
        x=json.loads(line)
        if x['result']!='D':
            continue
        count=tally.setdefault(x['pair'],Counter())
        count['draws']+=1
        loop=scan(x['moves'])
        if loop:
            count['loops']+=1
            count['long']+=int(loop['length']>=60)
            count['four']+=int(loop['period']==4)
            cases.append(dict(**x,**loop))
    cases.sort(key=lambda r:-r['length'])
    Path(folder+'-cycles.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in cases))
    print(folder,tally)
    for arm in tally:
        x=next((x for x in cases if x['pair']==arm),None)
        if x:
            print(*(x[k] for k in ('pair','family','seed','side','start','stop','period')))
