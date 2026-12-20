"""C21 frozen candidate generation and independent continuations."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
import csv
import fcntl
import json
import subprocess
import sys
import time
import traceback

from .c20_history import (OUT as PRIOR, e, f, read, require, digest, Game, Move, go,
                          adjudicate, position_hash, legal_moves, remaining, act, DENS)
from .c20_branches import compare, prefix

OUT=f.ROOT/'artifacts/runs/rl-c21/20261220-v1'
SEED='20261220'
BUDGET=read(PRIOR/'budget.json')


def save(path,obj):
    path=OUT/path
    path.parent.mkdir(exist_ok=True,parents=True)
    f._write(path,obj)


def rank(game,model,n):
    p=game.position
    engine=f.searchers[model]
    start=time.monotonic()
    normal=engine.search(p,max_nodes=n).to_dict()
    rows=compare(engine,p,[m.to_list() for m in legal_moves(p)])
    layers=[set(x['layers']) for x in rows if 'terminal' not in x]
    common=sorted(set.intersection(*layers)) if layers else ['2','4','6']
    for x in rows:
        x["move"]=list(x["move"])
        if 'terminal' in x:
            x['layers']={d:9999*x['score'] for d in ['2','4','6']}
        else:
            # Child mate scores are one edge closer than the root.
            for d,v in x['layers'].items():
                if abs(v)>9000:
                    x['layers'][d]=v-(1 if v>0 else -1)
            x['static']=x['wld'][0]-x['wld'][1]
    for d in common:
        for j,x in enumerate(sorted(rows,key=lambda x:(-x['layers'][d],x['move'])),1):
            x.setdefault('ranks',{})[d]=j
    a=normal['move']
    top={}
    tie=False
    if common:
        d=common[-1]
        rows.sort(key=lambda x:x['ranks'][d])
        for i,x in enumerate(rows):
            x['tie']=sum(y['layers'][d]==x['layers'][d] for y in rows)>1
            if i<5:
                top['S'+str(i+1)]=x['move']
        tie=len(rows)>3 and rows[2]['layers'][d]==rows[3]['layers'][d]
        top['U']=next((x['move'] for x in rows[:3] if x['move']!=a),None)
    return dict(hash=position_hash(p),ply=p.ply,nc=p.no_capture,R=remaining(p),N=n,model=model,
                A=a,normal=normal,common=common,depth=int(common[-1]) if common else 0,
                top=top,tie=tie,rows=rows,seconds=time.monotonic()-start)


def regress():
    for gid,k in [('T100-212',113),('T100-240',79),('T100-243',58),('M5-012',95),('T100-120',333)]:
        c,d=[read(PRIOR/'branches'/f'{gid}-{a}.json') for a in 'CD']
        r=c['row']
        require(c['log']['moves'][:k-1]==d['log']['moves'][:k-1],'prefix')
        g=prefix(c['log'],k-1)
        data=rank(g,r['model'],c['N'])
        if gid=='T100-120':
            require(len(data['rows'])==15 and data['R']==6,'clock')
            old=read(PRIOR/'probes'/f'{gid}.json')['compared']
        else:
            x=read(PRIOR/'divergences'/f'{gid}.json')
            require(x['k']==k and [a['log']['moves'][k-1]['move'] for a in (c,d)]==[x['C'],x['D']],'moves')
            old=x['layers']
        for y in old:
            z=next(q for q in data['rows'] if q['move']==y['move'])
            require(z.get('wld')==y.get('wld') and all(abs(z['layers'][a]-b)<1e-10 or
                    abs(b)>9000 and abs(z['layers'][a]-b)==1 for a,b in y['layers'].items()),'values '+gid)
        data['original']=[v['move'] for v in old]
        save('regression/'+gid+'.json',data)
        print(gid,data['depth'],[(j+1,x['text']) for j,x in enumerate(data['rows']) if x['move'] in data['original']],flush=True)


def openings(previous=None):
    cfg=read(e.BASE/'book/protocol.json')
    blocked=set(read(e.checked(cfg['blocked'])))
    def include(log):
        game=Game.replay(log)
        blocked.update(digest(f._family(p)) for p in game.positions[9:])
    for r in read(e.checked(cfg['book']))['games']:
        include(r['log'])
    for tier in e.COUNTS:
        for r in read(e.BASE/tier/'records.json'):
            gid=tier+'-%03d'%r['id']
            path=PRIOR/'games'/(gid+'.json')
            include(read(path)['log'] if path.exists() else read(e.checked(r['source']))['data']['log'])
    for sub in ['branches','cases','supplement']:
        for path in (PRIOR/sub).glob('*.json'):
            include(read(path)['log'])
    # make_openings checks raw keys via membership/intersection, so compare digests explicitly.
    count=120 if previous else 32
    if previous:
        for row in read(previous/'book.json')['rows']:
            include(row['log'])
        for sub in ('games','branches','references'):
            for path in (previous/sub).glob('*.json'):
                include(read(path)['log'])
    pool=f.make_openings(dict(opening_seed=76200000 if previous else 76100000,
                              opening_count=320 if previous else 160,opening_plies=16))
    rejected=[dict(seed=i,reason='generator') for i in pool['rejected_seeds']]
    rows=[]
    for a in sorted(pool['games'],key=lambda a:digest(SEED+str(a['seed']))):
        fam={digest(f._family(p)) for p in Game.replay(a['log']).positions[9:]}
        if fam & blocked:
            rejected.append(dict(seed=a['seed'],reason='protected'))
            continue
        i=len(rows)
        if i==count:
            break
        blocked.update(fam)
        rows.append(dict(**a,id=f'F{i:02}',side=1 if i%2==0 else -1,tier='T100' if previous or i<24 else 'D10'))
        if previous:
            rows[-1]['cohort']='control' if i%5==4 else 'loop'
    require(len(rows)==count,'opening shortage')
    save('book.json',dict(rows=rows,excluded=rejected,blocked=cfg['blocked']))
    return rows


def check():
    if (OUT/'STOP').exists() or time.monotonic()>=deadline:
        raise InterruptedError


def once(path,fn):
    if (OUT/path).exists():
        return read(OUT/path)
    for attempt in range(2):
        check()
        try:
            obj=fn()
            save(path,obj)
            return obj
        except InterruptedError:
            raise
        except Exception:
            save('errors/'+digest(path+str(time.time_ns()))+'.json',dict(path=path,error=traceback.format_exc()))
            if attempt:
                raise
        finally:
            save('clock.json',dict(seconds=time.monotonic()-start))


def teacher(game,visits):
    key='q'+str(time.time_ns())
    req=f.request_for(game.to_dict(),key,visits)
    t=time.monotonic()
    ans=sessions[visits].ask(req,independent=True)
    require(ans['chosen_move'] is not None,'surrender')
    return dict(id=key,move=ans['chosen_move'],seconds=time.monotonic()-t,visits=visits,
                wld_white=ans['search_stages'][0]['values']['white_wld'])


def play(row,log,key,forced=None,reference=False):
    g=Game.replay(log)
    initial=len(g.moves)
    n=BUDGET[row['tier']+'-H0']
    turns=[]
    begin=time.monotonic()
    with (f.Misty(f.binary,OUT/'logs'/(key+str(time.time_ns())+'.err')) if row['tier']=='T100' else nullcontext()) as opp:
        while not adjudicate(g.position):
            check()
            p=g.position
            own=p.side==row['side']
            if not turns and forced:
                r=dict(move=forced,actor='forced')
            elif own and reference:
                r=dict(**teacher(g,64),actor='D64')
            elif own:
                z=f.searchers['H0'].search(p,max_nodes=n).to_dict()
                r=dict(actor='H0',**{k:z[k] for k in ['nodes','value','seconds','pv','completed_depth','move']})
            elif opp:
                r=dict(actor='T100',**opp.choose(p,f.TIER))
            else:
                r=dict(actor='D10',**teacher(g,10))
            turns.append(r)
            g.push(Move(*r['move']))
    obj=g.to_dict()
    Game.replay(obj)
    return dict(id=key,family=row['id'],side=row['side'],tier=row['tier'],start=initial,
                elapsed=time.monotonic()-begin,turns=turns,log=obj,
                result=obj['result']['winner']*row['side'],handshake=opp.handshake if opp else None)


def nearby(p,s,r):
    return sum(v*s>0 and abs(x%7-3)+abs(x//7-DENS[-s]//7)<=r for x,v in enumerate(p.board))


def trigger(row,game):
    s=row['side']
    if row.get('cohort')=='loop':
        streak=0
        for j,p in enumerate(game.positions[20:-1],20):
            prev=game.positions[j-4]
            streak=streak+1 if p.board==prev.board and p.side==prev.side else 0
            if streak>=20 and p.side==s and remaining(p)>=40 and len(legal_moves(p))>=2:
                return j
        return None
    for p in game.positions[16:-1]:
        if p.side!=s:
            continue
        if row['tier']=='T100':
            if nearby(p,s,2) and remaining(p)>=40 and len(legal_moves(p))>=2:
                return p.ply
        elif nearby(p,-s,4)>=2:
            return p.ply
    return None


def probe(row,log,key,known=None):
    n=BUDGET[row['tier']+'-H0']
    game=Game.replay(log)
    path='ranks/'+key+'.json'
    data=once(path,lambda:rank(game,'H0',n))
    require(data['hash']==position_hash(game.position),'cached state')
    rec=once('teachers/'+key+'.json',lambda:dict(choice=known or teacher(game,64),
             ranking_sha=f.sha256_file(OUT/path),hash=data['hash']))
    require(rec['ranking_sha']==f.sha256_file(OUT/path),'ranking changed')
    return data,rec['choice']['move']


def group(row,log,key,known=None,full=True,repeat=False):
    g=Game.replay(log)
    p=g.position
    data,t=probe(row,log,key,known)
    moves=dict(A=data['A'],T=t)
    if full:
        moves.update({k:v for k,v in data['top'].items() if k not in ['S4','S5'] and v})
    if repeat:
        repeated=once('repeats/'+key+'.json',lambda:rank(g,'H0',data['N']))
        require(data['top']==repeated['top'] and data['A']==repeated['A'],'unstable rank')
    rows=[]
    for xy in sorted(set(map(tuple,moves.values())),key=lambda x:digest(SEED+key+str(x)+str(repeat))):
        m=Move(*xy)
        ident=key+('R' if repeat else '')+f'-{m.source}-{m.target}'
        branch=once('branches/'+ident+'.json',lambda:play(row,log,ident,list(xy)))
        require(branch['log']['moves'][:p.ply]==log['moves'] and branch['log']['moves'][p.ply]['move']==list(xy),'handoff')
        rows.append(dict(id=ident,move=xy,action=act(p,m),sources=[k for k,v in moves.items() if tuple(v)==xy],
                         result=branch['result'],elapsed=branch['elapsed']))
    save('groups/'+key+('R' if repeat else '')+'.json',dict(id=key,family=row['id'],side=row['side'],
         repeat=repeat,depth=data['depth'],tie=data['tie'],hash=data['hash'],ply=p.ply,rows=rows))
    print('group',key,repeat,data['depth'],[(x['sources'],x['result']) for x in rows],flush=True)
    return data['depth']>=4


def batch(rows,expanded=False):
    active=[]
    valid=0
    for i,row in enumerate(rows if expanded else rows[:24]):
        key=row['id']
        nat=once('games/'+key+'.json',lambda:play(row,row['log'],key))
        game=Game.replay(nat['log'])
        j=trigger(row,game)
        print('natural',key,j,nat['result'],flush=True)
        if j is not None:
            log=prefix(nat['log'],j).to_dict()
            active.append((row,log))
            if group(row,log,key) and row.get('cohort')!='control':
                valid+=1
                if valid<=4:
                    group(row,log,key,repeat=True)
        if i==7:
            save('pilot.json',dict(eligible=valid,trigger=len(active),seconds=time.monotonic()-start))
            print('PILOT',read(OUT/'pilot.json'),flush=True)
    if expanded:
        return
    follow=[]
    for row,log in active[:8]:
        key=row['id']
        t=read(OUT/'teachers'/(key+'.json'))['choice']
        ref=once('references/'+key+'.json',lambda:play(row,log,key+'ref',t['move'],True))
        changes=[]
        for i,turn in enumerate(ref['turns'][:24:2]):
            g=prefix(ref['log'],ref['start']+2*i)
            student=f.searchers['H0'].search(g.position,max_nodes=21194).to_dict()
            if student['move']!=turn['move'] and len(changes)<3:
                changes.append((i,g.to_dict(),turn))
        save('checks/'+key+'.json',dict(differences=[i for i,_,_ in changes],checked=min(12,(len(ref['turns'])+1)//2)))
        follow.append((row,[x for x in changes if x[0]>0]))
    for j in range(3):
        for row,changes in follow:
            if len(changes)>j:
                i,log,turn=changes[j]
                group(row,log,row['id']+'p'+str(i),turn,full=j==0)
    for row in rows[24:]:
        key=row['id']
        nat=once('games/'+key+'.json',lambda:play(row,row['log'],key))
        game=Game.replay(nat['log'])
        i=trigger(row,game)
        print('defense',key,i,flush=True)
        if i is not None and len(legal_moves(game.positions[i]))>1:
            group(row,prefix(nat['log'],i).to_dict(),key,full=False)


def run(previous=None):
    global start,deadline,sessions
    start=time.monotonic()-(read(OUT/'clock.json')['seconds'] if (OUT/'clock.json').exists() else 0)
    deadline=start+13500
    b=e.setup()
    prior=read(PRIOR/'manifest.json')['binding']
    for k in ('models','library','teacher','misty','identities','build'):
        require(json.loads(json.dumps(b[k]))==prior[k],k)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    stamp=dict(binding=b,seed=SEED,revision=revision,device='RTX4070 Laptop',workers=1,
               limits=f.TIER,tt=50000,history='fen only',resume='restart incomplete branch',budget=BUDGET)
    if (OUT/'manifest.json').exists():
        require(read(OUT/'manifest.json')==json.loads(json.dumps(stamp)),'manifest changed')
    else:
        save('manifest.json',stamp)
    regress()
    rows=(
        read(OUT/'book.json')['rows'] if (OUT/'book.json').exists() else openings(previous))
    print('book',len(rows),flush=True)
    with ExitStack() as stack:
        sessions={v:stack.enter_context(f.TeacherSession(f.DROOT,f.TEACHER,
                  OUT/'logs'/('cuda-'+str(v)+'-'+str(time.time_ns())),deadline+90)) for v in (64,10)}
        batch(rows,expanded=previous is not None)
    print('FINISHED',time.monotonic()-start,flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
