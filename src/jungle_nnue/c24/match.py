"""C24 locked colour pairs. H0 plays the external schedule only once."""
import time
from ..c23 import jobs,control as ctl
from ..c23.control import CFG,OUT,ROOT,read,write,sha,require
from ..c23.logic import initial_position, Game, Move, adjudicate, outcome,digest
from ..engine.native_misty import Misty


def schedule(book,stage,tag):
    external=stage=='external'
    n=CFG[stage+'_nodes']
    rows=book[stage]
    for i in range(0,len(rows),16):
        pending=[]
        for r in rows[i:i+16]:
            for seed in CFG['seeds']:
                pairs=[a+'-Misty' for a in CFG.get('external_arms',['R1','R2','R3'])] if external else CFG['pairs']
                for pair in pairs:
                    for side in (1,-1):
                        pending.append(jobs.task(r,stage,n,tag,seed,pair,side))
            if external:
                for side in (1,-1):
                    pending.append(jobs.task(r,stage,n,tag,0,'H0-Misty',side))
        yield sorted(pending,key=lambda j:digest(j['key']))


def vs_misty(job):
    p=jobs.path(job)
    if p.exists():
        jobs.validate(job,jobs.get(p))
        return sha(p)
    if ctl.STOP.exists() or time.monotonic()>=jobs.deadline:
        return None
    g=Game(initial_position())
    for xy in job['prefix']:
        g.push(Move(*xy))
    name=job['pair'].split('-')[0]
    label=name if name=='H0' else name+'-'+str(job['seed'])
    turns=[]
    start=time.monotonic()
    err=OUT/'misty'/(job['key']+'-'+str(time.time_ns())+'.err')
    with Misty(ROOT/CFG['misty']['path'],err) as opp:
        while not (end:=adjudicate(g.position)):
            q=g.position
            if q.side==job['side']:
                t=jobs.search(label,q,job['nodes'])
                t['actor']=label
            else:
                t=dict(opp.choose(q,CFG['misty']['limits']),side=q.side,actor='Misty')
            g.push(Move(*t['move']))
            turns.append(t)
    x=dict(**job,moves=[m.to_list() for m in g.moves],turns=turns,end=end.to_dict(),
           result=outcome(end.winner,job['side']),seconds=time.monotonic()-start)
    jobs.validate(job,x)
    write(p,jobs.compress(x))
    return sha(p)


def run(book,spec,tag):
    (OUT/'misty').mkdir(exist_ok=True)
    blocks=games=0
    for tier in ['main','standard','external']:
        ext=tier=='external'
        workers=jobs.Workers(spec,vs_misty if ext else jobs.play,8 if ext else 10)
        try:
            for i,work in enumerate(schedule(book,tier,tag)):
                ctl.check()
                batch=OUT/'blocks'/f'{tier}-{i:02}.json'
                ctl.tick(f'{tier} 第 {i+1} 批',pending_job=batch.stem,stage='S4')
                if batch.exists():
                    info=read(batch)
                    require(info['keys']==[j['key'] for j in work] and info['hashes']==
                            [sha(jobs.path(j)) for j in work],'block changed')
                else:
                    hashes=workers.batch(work)
                    write(batch,dict(freeze=tag,keys=[j['key'] for j in work],hashes=hashes))
                blocks+=1
                games+=len(work)
                ctl.s['complete'].update(paired_blocks=blocks,matches=games)
                ctl.tick(f'{tier} 完成 {i+1} 批',batch)
        finally:
            workers.close()
    require(games==CFG.get('total_games',14720),'game count')
