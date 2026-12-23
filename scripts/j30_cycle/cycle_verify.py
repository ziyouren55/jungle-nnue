"""Offline cycle-root checks, independent of training and search."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import streams
from jungle_nnue.c23.logic import Game, Move, initial_position, legal_moves, need, adjudicate, outcome, digest, fingerprint
from jungle_nnue.c26.cycles import game, decode

ARMS=('W','T','U','E','R','T1','U1')
CELLS=((2521,-1),(2521,1),(2522,-1),(2522,1))


def read(path):
    return json.loads(path.read_bytes())


def games(path):
    with path.open() as f:
        for l in f:
            yield json.loads(l)


def anchor(x):
    g=game(x)
    loop=streams.first_loop([(p.board,p.side) for p in g.positions])
    if not loop:
        return
    _,period,h=loop
    j=h+int(g.positions[h].side!=x['side'])
    if j>=len(g.moves):
        return
    p=g.positions[j]
    if len(legal_moves(p))<2 or min(400-j,200-p.no_capture)<20:
        return
    return dict(family=x['family'],seed=x['seed'],side=x['side'],key=x['key'],sha=x['sha'],
                loop=list(loop),root=j,reference=g.moves[j-period].to_list())


def choose(records):
    buckets={k:{} for k in CELLS}
    for x in records:
        r=anchor(x)
        if r:
            group=buckets[r['seed'],r['side']]
            need(r['family'] not in group,'duplicate source')
            group[r['family']]=r
    chosen=[]
    used=set()
    def priority(f):
        return digest('J30-root-v1|'+f)
    while True:
        for cell in CELLS:
            left=set(buckets[cell])-used
            if not left:
                return chosen
            family=min(left,key=priority)
            used.add(family)
            chosen.append(buckets[cell][family])


def interval(v):
    a=np.asarray(v,dtype=float)
    idx=np.random.default_rng(300032).integers(len(a),size=(10000,len(a)))
    lo,hi=np.quantile(a[idx].mean(axis=1),[.025,.975],method='linear')
    return [float(a.mean()),float(lo),float(hi)]


def compute(d):
    scope=read(d/'freeze.json')
    roots=scope['roots']
    n=len(roots)
    need(n%16==0 and 32<=n<=192 and scope['arms']==list(ARMS),'size')
    src=list(games(d/'original.jsonl'))
    need(len(src)==1024 and choose(src)[:n]==roots,'root selection')
    source={x['key']:x for x in src}
    data={}
    for x in games(d/'branches.jsonl'):
        i=x['index']
        a=x['arm']
        need(0<=i<n and a in ARMS and (i,a) not in data,'arm')
        r=roots[i]
        orig=source[r['key']]
        j=r['root']
        need(x['key']==fingerprint([fingerprint(scope),i,a]) and x['side']==r['side'],'job')
        need(x['moves'][:2*j]==orig['moves'][:2*j] and len(x['moves'])>2*j,'prefix')
        g=game(x)
        need(g.positions[j].side==r['side'] and x['move']==g.moves[j].to_list(),'move')
        if a=='W':
            need(orig['moves']==x['moves'] and orig['end']==x['end'],'control did not reproduce')
        data[i,a]=x
    need(len(data)==n*len(ARMS),'incomplete')
    for i in range(n):
        for a in ['T','U']:
            t=data[i,a+'1']
            need(t['move']==data[i,a]['move'],'first decision')
            if t['move']==data[i,'W']['move']:
                need(t['moves']==data[i,'W']['moves'],'same W first')
        if data[i,'T1']['move']==data[i,'U1']['move']:
            need(data[i,'T1']['moves']==data[i,'U1']['moves'],'same intervention')
    result={a:[data[i,a]['result'] for i in range(n)] for a in ARMS}
    vec={k:np.array(['LDW'.index(x)/2 for x in v]) for k,v in result.items()}
    summary={}
    for a in ARMS:
        transitions=Counter(p+q for p,q in zip(result['W'],result[a]))
        summary[a]=dict(wdl=[result[a].count(y) for y in 'WDL'],score=float(vec[a].mean()),
                        vs_W=interval(vec[a]-vec['W']),transitions=dict(transitions),
                        changed=sum(data[i,a]['move']!=data[i,'W']['move'] for i in range(n)),
                        cycle_move=sum(data[i,a]['move']==r['reference'] for i,r in enumerate(roots)))
    contrasts={}
    for key in ['T1-U1','T-U','T-T1','U-U1','E-R']:
        a,b=key.split('-')
        z=vec[a]-vec[b]
        contrasts[key]=dict(score=interval(z),seed=[float(z.reshape(-1,4)[:,i:i+2].mean()) for i in (0,2)],
                            decisions=sum(data[i,a]['move']!=data[i,b]['move'] for i in range(n)))
    return dict(n=n,total=len(data),arms=summary,contrasts=contrasts)


def report(s):
    def ci(t):
        return f'{100*t[0]:+.2f} [{100*t[1]:+.2f}, {100*t[2]:+.2f}]'
    lines=['# 循环根干预诊断','',
           f"2026-12-23，C30 的 {s['n']} 个不同 W 开局，共 {s['total']} 条续局。W 全部复现原轨迹。",
           'T1、U1 只接管第一步，再由 W 接手。其余各臂接管至终局。主诊断 T1 减 U1 为 '+
           ci(s['contrasts']['T1-U1']['score'])+' 个百分点。本表仅解释 W 到达的循环，沿用旧赛棋谱，不构成独立新开局复验。','',
           '|组|胜 / 和 / 负|相对 W 改变首着|仍走原周期动作|原和转胜 / 负|相对 W 得分差与 95% 区间，百分点|',
           '|---|---|---:|---:|---|---|']
    for a in ARMS:
        v=s['arms'][a]
        t=v['transitions']
        lines.append(f"|{a}|{' / '.join(map(str,v['wdl']))}|{v['changed']}|{v['cycle_move']}|{t.get('DW',0)} / {t.get('DL',0)}|{ci(v['vs_W'])}|")
    lines+=['','更多对照、种子分项和结果转移见 scores.json。解压后运行 python3 -B verify.py，需要 Python 3.11+ 与 NumPy。原始逐手搜索和 Misty 响应保留在原机。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    d=Path('.')
    for l in (d/'SHA256SUMS').read_text().splitlines():
        h,p=l.split('  ',1)
        need(hashlib.sha256((d/p).read_bytes()).hexdigest()==h,p)
    r=compute(d)
    need(read(d/'scores.json')==r,'statistics')
    print(json.dumps(dict(replayed=r['total'],controls=r['n'],passed=True)))
