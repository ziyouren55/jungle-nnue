"""Render the frozen cycle intervention casebook as a self-contained paired viewer."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

from jungle_nnue.c26.cycles import game,decode
from jungle_nnue.captures import RIVER, TRAPS, DENS
from jungle_nnue.engine.rules import initial_position

BASE=Path(__file__).resolve().parents[1]/'artifacts/runs'
DEST=BASE/'rl-j30-night/20261222-v1'
LABEL={'W':'胜','D':'和','L':'负'}
PIECES='·鼠猫犬狼豹虎狮象'


def xy(i):
    return 'abcdefg'[i%7]+str(i//7+1)


def coord(move):
    return ''.join(xy(i) for i in move)


def load(folder,tag):
    root=BASE/folder/'20261223-v1'
    d=json.loads((root/'archive.json').read_bytes())
    p=root/d['name']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==d['sha256']
    with zipfile.ZipFile(p) as z:
        roots=json.loads(z.read('freeze.json'))['roots']
        original={x['key']:x for x in map(json.loads,z.open('original.jsonl'))}
        branches={(x['index'],x['arm']):x for x in map(json.loads,z.open('branches.jsonl'))}
    cases=[]
    for i,r in enumerate(roots):
        base=original[r['key']]
        j=r['root']
        for arm in ('T1','U1'):
            if (i,arm) not in branches:
                continue
            single=branches[i,arm]
            if single['move']==decode(base['moves'])[j]:
                continue
            states={}
            for key,record in [('W',base),(arm,single),(arm[0],branches.get((i,arm[0])))]:
                if record is None:
                    continue
                g=game(record)
                moves=decode(record['moves'])
                assert len(moves)==g.position.ply and moves[:j]==decode(base['moves'])[:j]
                assert g.positions[j].side==r['side']
                states[key]=dict(moves=moves,outcome=LABEL[record['result']],reason=record['end']['reason'],
                                 action=coord(moves[j]),piece=PIECES[abs(g.positions[j].board[moves[j][0]])])
            cases.append(dict(batch=tag,idx=i,arm=arm,family=r['family'],seed=r['seed'],side=r['side'],
                              root=j,loop=r['loop'],states=states))
    return cases


def render(include_second=True):
    cases=load('rl-j30-cycle','C30')
    if include_second:
        cases+=load('rl-j30-recheck','复查')
    cases.sort(key=lambda r:(r['states']['W']['outcome']==r['states'][r['arm']]['outcome'],r['batch'],r['idx'],r['arm']))
    with (DEST/'cycle-cases.csv').open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['批次','索引','开局','训练线','我方','根半步','周期','策略','W原着','单步选择','原结果','单步结果','持续接手结果'])
        for r in cases:
            a=r['arm']
            s=r['states']
            w.writerow([r[k] for k in ('batch','idx','family','seed','side','root')]+[r['loop'][1],a,s['W']['action'],
                        s[a]['action'],s['W']['outcome'],s[a]['outcome'],s.get(a[0],{}).get('outcome','')])
    data=dict(cases=cases,start=initial_position().board,river=sorted(RIVER),dens=list(DENS.values()),
              traps=sorted(TRAPS[1]|TRAPS[-1]),pieces=PIECES)
    text=Path(__file__).with_suffix('.html').read_text().replace('/*RECORDS*/',json.dumps(data,ensure_ascii=False,separators=(',',':')))
    (DEST/'J30-cycle-replay.html').write_text(text)
    print('Verified replay cases',len(cases))


if __name__=='__main__':
    import sys
    render('--first-only' not in sys.argv)
