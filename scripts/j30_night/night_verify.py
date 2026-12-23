"""Reconstruct a paired evaluation from moves and re-adjudicate without any models."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from jungle_nnue.c23.logic import (family, fingerprint, need, opening, order,
    Game, initial_position, Move, adjudicate, position_hash, probability, zscore)
from jungle_nnue.engine.rules import Position
from jungle_nnue.c26.cycles import game, loops, decode

SEEDS=(2521,2522)


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    with p.open() as f:
        for text in f:
            yield json.loads(text)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def samples(d):
    for seed in SEEDS:
        sets=[]
        for a in 'RE':
            root=d/f'{a}-{seed}'
            cfg=read(root/'config.json')
            r=read(root/'result.json')
            ids=order(65536,seed+100000)
            need(cfg['seed']==seed and cfg['arm']==a and cfg['order']==fingerprint(ids),'shuffle')
            need(r['key']==fingerprint(cfg) and r['step']==8192 and r['probes']>=262 and
                 r['errors'][0]<1e-5 and max(r['errors'][1:])<1e-12,'export')
            need(cfg['checkpoint']==read(d/'manifest.json')['base_checkpoints'][str(seed)],'W start')
            need(r['ref']==read(d/'models.json')['models'][f'{a}-{seed}'],'model')
            slots=list(lines(root/'slots.jsonl'))
            need(len(slots)==65536 and len(set(z[0] for z in slots))==4096,'size')
            need(all(z[0]==slots[(k//16)*16][0] and 0<=z[3]<=1 and z[4] in (0,.5,1)
                     for k,z in enumerate(slots)),'slot')
            loss=0.
            for i,t in zip(ids[:16],r['first'],strict=True):
                need(slots[i][2:]==[t['id'],t['q'],t['z']],'first batch')
                w,l,draw=t['p']
                loss+=abs(w+draw/2-(t['q']+t['z'])/2)**2.5
            need(abs(loss/16-r['first'][0]['batch_loss'])<1e-6,'loss')
            for i in range(4608,8193,512):
                q=read(root/f'step-{i}.json')
                need(q['step']==i and q['key']==r['key'],'checkpoint')
            sets.append((slots,cfg))
        (r,c),(e,b)=sets
        need(all(c[k]==b[k] for k in c if k not in ('sha','arm')),'control')
        need(all(i[0]==j[0] for i,j in zip(r,e)),'family order')
        seen=set()
        for idx,x in zip(range(4096),lines(d/f'source-{seed}.jsonl'),strict=True):
            g=Game(initial_position())
            for mv in decode(x['moves']):
                g.push(Move(*mv))
            end=adjudicate(g.position)
            need(x['seed']==seed and end and end.to_dict()==x['end'] and x['family'] not in seen,'source')
            seen.add(x['family'])
            t=idx*16
            for row,(ply,v,kind,n,depth) in zip(r[t:t+16]+e[t:t+16],x['labels'],strict=True):
                p=g.positions[ply]
                need(16<=ply<len(g.moves) and 0<n<=8192 and depth>0 and
                     row==[x['family'],ply,position_hash(p),probability(v,kind),zscore(p.side,end.winner)],'target')
        old={v[2] for v in r}
        cov=read(d/f'coverage-{seed}.json')
        need(cov['additional']==len({v[2] for v in e}-old) and
             cov['overlap']==sum(v[2] in old for v in e),'coverage')


def score(x):
    return float(x.mean())


def wdl(x):
    return [int((x==v).sum()) for v in (1,.5,0)]


def interval(x):
    y=x.mean(axis=(1,2))
    n=len(y)
    ix=np.random.default_rng(300031).integers(n,size=(10000,n))
    lo,hi=np.quantile(y[ix].mean(axis=1),[.025,.975],method='linear')
    return [float(y.mean()),float(lo),float(hi)]


def paired(a,b):
    a,b=np.broadcast_arrays(a,b)
    diff=a-b
    trans={p+q:int(((b==i/2)&(a==j/2)).sum()) for i,p in enumerate('LDW') for j,q in enumerate('LDW')}
    return dict(score=interval(diff),seed=diff.mean(axis=(0,2)).tolist(),side=diff.mean(axis=(0,1)).tolist(),
                transition=trans,**{p:interval((a==i/2)*1.-(b==i/2)) for i,p in enumerate('LDW')})


def describe(x):
    return dict(WDL=wdl(x),score=score(x),by_line=[wdl(x[:,j]) for j in range(x.shape[1])],
                by_side=[wdl(x[:,:,j]) for j in range(2)])


def compute(d):
    seal=read(d/'match-freeze.json')
    for k,h in seal.items():
        need(digest(d/k)==h,k)
    for k,h in read(d/'freeze.json').items():
        if k!='book':
            need(digest(d/('history-audit.json' if k=='history' else 'manifest.json'))==h,k)
    b=read(d/'budget.json')
    mode=b['mode']
    need(mode in ('scale','confirm') and read(d/'manifest.json')['mode']==mode,'mode')
    if mode=='scale':
        samples(d)
    a,c=('E','R') if mode=='scale' else ('T','U')
    pairs=[a+'-'+c,a+'-W',c+'-W']
    n,m=b['n'],b['m']
    schedule=read(d/'schedule.json')
    exp={'external':(n,21194,[arm+'-Misty' for arm in (a,c,'W','H0')]),
         'main':(m,3072,pairs),'bridgeexternal':(n//2,21194,['B6-Misty','B1-Misty'])}
    need(schedule['bridgeexternal']['rows']==schedule['external']['rows'][:n//2],'bridge prefix')
    keys=set()
    total=0
    arrays={}
    diag={}
    for tier,(size,nodes,arms) in exp.items():
        plan=schedule[tier]
        need(plan['pairs']==arms and plan['nodes']==nodes and len(plan['rows'])==size,'schedule')
        book={r['id']:r['moves'] for r in plan['rows']}
        need(len(book)==size,'unique')
        if tier!='bridgeexternal':
            for r in plan['rows']:
                g=opening(r['seed'])
                need(str(r['seed'])==r['id'] and [m.to_list() for m in g.moves]==r['moves'],'opening')
                ks=[family(p) for p in g.positions[9:]]
                need(ks==r['keys'] and not keys.intersection(ks),'overlapping openings')
                keys.update(ks)
        def seeds(p):
            return (0,) if p=='H0-Misty' else SEEDS
        results={}
        stats={k:Counter() for k in arms}
        with (d/'matches'/(tier+'.csv')).open() as f:
            for x,row in zip(lines(d/'matches'/(tier+'.jsonl')),csv.DictReader(f),strict=True):
                p,s,u,v=x['pair'],x['seed'],x['family'],x['side']
                need(p in arms and s in seeds(p) and v in (-1,1) and u in book,'identity')
                key=(p,s,u,v)
                need(key not in results and x['nodes']==nodes and all(str(x[k])==value for k,value in row.items()),'csv')
                job=dict(stage=tier,freeze=fingerprint(seal),seed=s,pair=p,side=v,nodes=nodes,family=u,prefix=book[u])
                need(x['key']==fingerprint(job) and decode(x['moves'])[:16]==book[u],'job')
                g=game(x)
                first,longest=loops(g)
                need(first==x['first'] and longest==x['longest'],'cycle')
                y=x['result']
                results[key]='LDW'.index(y)/2
                if first:
                    stats[p][y+'_loop']+=1
                    if longest['length']>=60:
                        stats[p][y+'_long']+=1
                total+=1
        diag[tier]=stats
        arrays[tier]={p.split('-')[0] if p.endswith('-Misty') else p:
            np.array([[[results[p,s,u,v] for v in (-1,1)] for s in seeds(p)] for u in book]) for p in arms}
    need(total==b['total']==18*n+12*m,'count')
    ext,low,old=(arrays[k] for k in exp)
    dif={p:paired(ext[p.split('-')[0]],ext[p.split('-')[1]]) for p in pairs+[k+'-H0' for k in (a,c,'W')]}
    dif['B6-B1']=paired(old['B6'],old['B1'])
    dif['W-B1']=paired(ext['W'][:n//2],old['B1'])
    dif['W-B6']=paired(ext['W'][:n//2],old['B6'])
    primary=dif[pairs[0]]
    ci=primary['score']
    gates=dict(positive=ci[1]>0,lines=min(primary['seed'])>0,over_W=dif[a+'-W']['score'][0]>0,
               wins=primary['W'][0]>0,losses=primary['L'][0]<=.02,internal=score(low[pairs[0]])>=.47)
    return dict(mode=mode,total=total,primary=pairs[0],gates=gates,confirm=all(gates.values()),
                external={k:describe(v) for k,v in {**ext,**old}.items()},
                internal={k:dict(**describe(v),ci=interval(v)) for k,v in low.items()},
                contrasts=dif,cycles=diag)


def report(r):
    def ci(v):
        return f'{100*v[0]:+.2f} [{100*v[1]:+.2f}, {100*v[2]:+.2f}]'
    p=r['primary']
    z=r['contrasts'][p]['score']
    verdict='正向' if z[1]>0 else '负向' if z[2]<0 else '证据不足'
    text=['# J30 夜间独立实验','',
          '2026-12-23 · PT-Terra-H512 · '+str(r['total'])+' 盘。保留正式 H0。','',
          f'主指标 {p} 对 Misty 得分差为 {ci(z)} 个百分点，{verdict}。'+
          ('达到扩大确认条件。' if r['confirm'] else '未达到扩大确认条件。'),'',
          'W 为原 4096 步。'+('E 同局扩取，R 重复，均从 W 续训至 8192 步。' if p=='E-R' else 'T 为循环分支，U 为普通分支。')+
          'B6 与 B1 只用外赛族前半，不以跨样本的绝对排名判优。双方固定节点，未等时。','',
          '|组别|对 Misty 胜 / 和 / 负|得分率|','|---|---|---|']
    for k,t in r['external'].items():
        text.append(f"|{k}|{' / '.join(map(str,t['WDL']))}|{t['score']:.2%}|")
    text+=['','|比较|配对差和 95% 区间（百分点）|','|---|---|']
    text+=[f"|{k}|{ci(t['score'])}|" for k,t in r['contrasts'].items()]
    text+=['','只把第一项作为主检验。开局族成组重采样，未覆盖训练种子总体。内赛和循环诊断见 scores.json。两线顺序为 2521、2522，颜色为负、正，转移键为对照结果后接实验结果。','',
           '在解压目录运行 python3 -B verify.py，需要 Python 3.11+ 与 NumPy。它重放全部对局、核对终局与统计。原始搜索响应、历史库、训练权重及优化器留在原机。']
    return '\n'.join(text)+'\n'


if __name__=='__main__':
    d=Path('.')
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,path=line.split('  ',1)
        need(digest(d/path)==h,'checksum '+path)
    result=compute(d)
    need(result==read(d/'scores.json'),'statistics')
    print(json.dumps(dict(passed=True,total=result['total'],primary=result['primary'])))
