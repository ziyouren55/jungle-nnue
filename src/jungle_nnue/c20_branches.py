"""C20 single-worker continuation scheduler. Stop with OUT/STOP, resume by rerunning."""
from contextlib import ExitStack, nullcontext
import fcntl
from pathlib import Path
import time
import traceback

from .c20_history import (OUT, f, e, FIX, read, save, require, legal_moves, Move,
                          go, act, adjudicate, position_hash, digest, json, subprocess)
from .c19_cycle_probe import prefix


def source(row):
    name=row['game_id']
    file=e.BASE/row['tier']/('game-'+name.split('-')[1]+'.json')
    require(f.sha256_file(file)==row['sha'],'source')
    g=read(file)['data']
    p=prefix(g['log'],row['k']-1)
    require(position_hash(p.position)==row['hash'] and p.position.side==row['side'],'root')
    return g,p


def compare(engine,p,moves):
    rows=[]
    for xy in sorted(set(map(tuple,moves))):
        m=Move(*xy)
        require(m in legal_moves(p),'probe action')
        q=go(p,m)
        end=adjudicate(q)
        line=dict(move=xy,text=act(p,m),layers={})
        if end:
            line.update(terminal=end.to_dict(),score=end.winner*p.side)
        else:
            w,l,d=engine.evaluator.probabilities(q)
            line['wld']=[l,w,d]
            r=engine.search(q,max_nodes=32768,max_depth=5).to_dict()
            line['evidence']=r
            for it in r['iterations']:
                if it['depth'] in [1,3,5]:
                    line['layers'][str(it['depth']+1)]= -it['value']
        rows.append(line)
    return rows


def ask(t,game,key,v):
    req=f.request_for(game.to_dict(),key,v)
    start=time.monotonic()
    ans=t.ask(req,independent=True)
    if ans['action']['kind']=='surrender':
        return dict(move=None,surrender=True)
    return dict(move=ans['chosen_move'],wld_white=ans['search_stages'][0]['values']['white_wld'],
                seconds=time.monotonic()-start,id=key)


def probe(row,g,game,teacher,N,key):
    p=game.position
    engine=f.searchers[row['model']]
    a,b=[engine.search(p,max_nodes=n).to_dict() for n in (N,4*N)]
    t=ask(teacher,game,key,64)
    require(t['move'] is not None,'teacher surrender at root')
    o=g['log']['moves'][p.ply]['move']
    moves=[o,a['move'],b['move'],t['move']]
    actions=legal_moves(p)
    if row['game_id']=='T100-120' and row['k']==333:
        moves.extend(m.to_list() for m in actions)
    else:
        for m in actions:
            if m.to_list() not in moves and go(p,m).board!=game.positions[-5].board:
                moves.append(m.to_list())
                break
    return dict(row=row,N=N,O=dict(move=o),A=a,B=b,T=t,legal=[m.to_list() for m in actions],
                compared=compare(engine,p,moves))


def live(row,arm,first,g,N,teacher,enemy,key,deadline,partial=False):
    start=time.monotonic()
    u=row['side']
    tier=row['tier']
    game=prefix(g['log'],row['k']-1)
    turns=[]
    engine=f.searchers[row['model']]
    with (nullcontext() if tier=='D10' else f.Misty(f.binary,OUT/'logs'/(key+'.err'))) as m:
        while not adjudicate(game.position):
            p=game.position
            ident=key+'-'+str(p.ply)
            if (OUT/'STOP').exists() or time.monotonic()>deadline:
                raise InterruptedError
            if partial and len(turns)==12:
                break
            if not turns:
                r=dict(move=first)
                actor=arm
            elif p.side==u and arm=='D':
                r=ask(teacher,game,ident,64)
                actor='D64'
            elif p.side==u:
                actor=row['model']
                result=engine.search(p,max_nodes=N).to_dict()
                r={k:result[k] for k in ('move','value','nodes','completed_depth','pv','seconds','stop_reason')}
            elif tier=='D10':
                actor='D10'
                r=ask(enemy,game,ident,10)
            else:
                actor='misty'
                r=m.choose(p,e.clock(row,actor,[]))
            turns.append(dict(actor=actor,**r))
            if r['move'] is None:
                break
            game.push(Move(*r['move']))
            if len(turns)%8==0:
                save('progress.json',dict(key=key,ply=game.position.ply,turns=turns))
        log=game.to_dict()
        f.Game.replay(log)
        return dict(key=key,row=row,arm=arm,N=N,turns=turns,log=log,elapsed=time.monotonic()-start,
                    handshake=m.handshake if m else None,status='terminal' if log['result'] else
                    ('partial' if partial else 'surrender'))


def run():
    launch=time.monotonic()
    binding=e.setup()
    manifest=read(OUT/'manifest.json')
    for key in ('models','identities','teacher','build','misty','library'):
        require(json.loads(json.dumps(binding[key]))==manifest['binding'][key],key)
    rows=read(OUT/'roots.json')
    budgets=read(OUT/'budget.json')
    stamp=str(time.time_ns())
    logs=OUT/'logs'
    logs.mkdir(exist_ok=True)
    version=dict(hashes={s:f.sha256_file(OUT/s) for s in ('roots.json','budget.json','manifest.json','features/fixtures.json')},
                 code=f.sha256_file(Path(__file__)),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    if (OUT/'freeze.json').exists():
        prior=read(OUT/'freeze.json')
        require(prior['hashes']==version['hashes'] and prior['code']==version['code'],'freeze mismatch')
    else:
        save('freeze.json',version)
    spent=read(OUT/'clock.json')['spent'] if (OUT/'clock.json').exists() else 130
    deadline=launch+14400-1200-spent
    print('start',stamp,version['revision'],len(rows),flush=True)
    with ExitStack() as stack:
        def session(role):
            return stack.enter_context(f.TeacherSession(f.DROOT,f.TEACHER,logs/(role+stamp),
                                                       time.perf_counter()+max(60,deadline-time.monotonic()+120)))
        teacher=session('D64')
        enemy=None
        for i,row in enumerate(rows):
            gid=row['game_id']
            N=budgets[row['tier']+'-'+row['model']]
            if time.monotonic()>deadline or (OUT/'STOP').exists():
                break
            g,game=source(row)
            if row['tier']=='D10' and enemy is None:
                enemy=session('D10')
            path='probes/'+gid+'.json'
            if not (OUT/path).exists():
                save(path,probe(row,g,game,teacher,N,'root-'+gid))
            pr=read(OUT/path)
            require(pr['row']==row and pr['N']==N,'cached probe')
            first={a:pr[a]['move'] for a in 'ABOT'}
            first.update(C=first['T'],D=first['T'])
            seq='ABCD'[i%4:]+'ABCD'[:i%4]
            if gid in ('T100-212','T100-120','D10-010','M5-056'):
                seq='AR'+seq.replace('A','')
                first['R']=first['A']
            if gid in FIX and first['O']!=first['A']:
                seq+='O'
            if gid=='T100-120':
                opts=[c for c in pr['compared'] if '×' not in c['text']]
                depth=max(set.intersection(*(set(c['layers']) for c in opts)),default=None)
                if depth:
                    best=max(opts,key=lambda c:c['layers'][depth])
                    if best['move'] not in [first[a] for a in seq]:
                        seq+='X'
                        first['X']=best['move']
            print('root',i,gid,first,flush=True)
            for a in seq:
                dest='branches/'+gid+'-'+a+'.json'
                if (OUT/dest).exists():
                    prev=read(OUT/dest)
                    require(prev['row']==row and prev['turns'][0]['move']==first[a],'cached result')
                    continue
                key=gid+'-'+a+'-'+stamp
                for attempt in range(2):
                    try:
                        result=live(row,a,first[a],g,N,teacher,enemy,key+str(attempt),deadline,
                                    partial=a=='R' and row['tier']=='M5')
                        save(dest,result)
                        print(gid,a,result['log']['result'],len(result['turns']),round(result['elapsed'],2),flush=True)
                        break
                    except InterruptedError:
                        print('interrupted',key,flush=True)
                        return
                    except Exception:
                        save('errors/'+key+str(attempt)+'.json',dict(error=traceback.format_exc()))
                        traceback.print_exc()
                        if attempt:
                            raise
                    finally:
                        save('clock.json',dict(spent=spent+time.monotonic()-launch))
    print('scheduler exit',flush=True)


if __name__=='__main__':
    with (OUT/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
