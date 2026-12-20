"""Offline C22 audit. Run python3 -B verify.py in the extracted archive."""
import csv
import hashlib
import json
from pathlib import Path

from jungle_nnue.engine.game import Game, position_hash
from jungle_nnue.engine.rules import Position, Move, legal_moves, adjudicate
from jungle_nnue.c22_policy import select, trigger
from jungle_nnue.c22_summary import summary


def check(ok, name):
    if not ok:
        raise ValueError(str(name))


def read(name):
    return json.loads(Path(name).read_text())


def table(name):
    return list(csv.DictReader(Path(name+'.csv').read_text().splitlines()))


def verify():
    for line in Path('checksums.sha256').read_text().splitlines():
        digest, path=line.split('  ',1)
        check(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path)
    initial=Position.from_dict(read('initial.json'))
    records={}
    for line in Path('games.jsonl').read_text().splitlines():
        x=json.loads(line)
        check(x['id'] not in records,x['id'])
        g=Game(initial)
        for m in x['moves']:
            g.push(Move(*m))
        end=adjudicate(g.position)
        check(end and end.reason==x['reason'] and end.winner*x['side']==x['result'],x['id'])
        records[x['id']]=x
    # Reconstruct decisions solely from the recorded prefix and layer scores.
    decisions={}
    for line in Path('rankings.jsonl').read_text().splitlines():
        r=json.loads(line)
        g=Game(initial)
        for m in r['prefix']:
            g.push(Move(*m))
        p=g.position
        check(position_hash(p)==r['hash'] and p.ply==r['ply'] and p.side==r['side'],'root')
        check(sorted(t['move'] for t in r['rows'])==[m.to_list() for m in legal_moves(p)],'legal')
        layers=[set(t['layers']) for t in r['rows'] if t['bound']!='terminal']
        d=max(map(int,set.intersection(*layers)),default=0) if layers else 6
        check(d==r['depth'],'depth')
        if d:
            check(r['rows']==sorted(r['rows'],key=lambda t:(-t['layers'][str(d)],t['move'])),'rank')
        s=select(g,r)
        s['moves']['B']=r['B']
        check(s==r['choice'] and s['moves']['B'] in [m.to_list() for m in legal_moves(p)],'selector')
        check(r['budget']==r['normal']['nodes']+(sum(t['nodes'] for t in r['rows']) if s['ranked'] else 0),'budget')
        check(r['id'] not in decisions,'duplicate')
        decisions[r['id']]=r
    data=[]
    seen=set()
    families=table('families')
    actions={(t['root'],t['tier'],t['label']):t['id'] for t in table('actions')}
    for i,row in enumerate(families):
        k=row['id']
        nat=records[k]
        side=1 if i%2==0 else -1
        check(side==nat['side']==int(row['side']) and nat['moves'][:16]==json.loads(row['opening']),'book')
        g=Game(initial)
        for m in nat['moves']:
            g.push(Move(*m))
        j=trigger(g,side)
        check((j is not None)==(k in decisions),k)
        if j is None:
            continue
        r=decisions[k]
        check(r['side']==side and r['prefix']==nat['moves'][:j] and r['ply']==j,'prefix')
        m=r['choice']['moves']
        y=dict(reason=r['choice']['reason'],depth=r['depth'],changed=m['A']!=m['G'])
        for tier in ['T100','M','M2']:
            for label,move in m.items():
                if not move:
                    continue
                ident=f'{k}-{tier}-{move[0]}-{move[1]}'
                if ident not in records:
                    check(tier!='T100' or label not in 'AGUB','incomplete main')
                    continue
                b=records[ident]
                check(b['side']==side and b['moves'][:j+1]==r['prefix']+[move],'handoff')
                check(actions[k,tier,label]==ident,ident)
                seen.add(ident)
                if tier=='T100':
                    y[label]=b['result']
        data.append(y)
    check(len(seen)+len(families)==sum(k.startswith('C') for k in records),'orphan')
    check(summary(data,len(families),len(decisions))==read('summary.json'),'score')
    for x in table('alternate'):
        key=x['id']
        t=records[actions[key,'T100',x['label']]]
        u=records[actions[key,x['tier'],x['label']]]
        check(t['result']==int(x['t100']) and u['result']==int(x['fixed']),'alternate')
    for k,a,m in read('extra2.json')['jobs']:
        check(decisions[k]['choice']['moves'][a]==m and (k,'M2',a) in actions,'supplement')
    scores=table('outcomes')
    check(len(scores)==len(data),'outcome count')
    for x,y in zip(scores,data):
        for a in 'AGUB':
            if a in y:
                check(int(x[a])==y[a],'csv outcome')
    for row in table('counter'):
        key=row['id']
        ref=records['original-'+'-'.join(key.split('-')[:3])]
        n=next(int(r['ply']) for r in table('old') if r['reference']==ref['id'])+int(row['step'])-1
        check(records[key]['moves'][:n+1]==ref['moves'][:n]+[json.loads(row['forced'])],'counter')
    for row in table('old'):
        a=records[row['reference']]
        b=records[row['branch']]
        n=int(row['ply'])+1
        check(a['moves'][:n]==b['moves'][:n] and a['side']==b['side'],'old handoff')
        check(a['result']==int(row['original']) and b['result']==int(row['result']),'old result')
    return dict(games=len(records),decisions=len(data),branches=len(seen),families=len(families))


if __name__=='__main__':
    print(json.dumps(verify()))
