"""Post hoc T100 second decision contrast on all 16 non-fixture roots."""
import time
from .c20_history import OUT, f, e, read, save, sheet, require, Game, position_hash, Move, adjudicate, act
from .c19_cycle_probe import prefix


def run():
    e.setup()
    results=[]
    roots=[r for r in read(OUT/'roots.json') if r['tier']=='T100' and r['label']!='fixed']
    require(len(roots)==16,'T100 coverage')
    start=time.monotonic()
    for idx,row in enumerate(roots):
        gid=row['game_id']
        data={a:read(OUT/'branches'/f'{gid}-{a}.json') for a in 'CD'}
        baseline=data['C']
        log=baseline['log']
        i=next(j for j,(a,b) in enumerate(zip(log['moves'],data['D']['log']['moves'])) if a!=b)
        require(i>=row['k'] and prefix(log,i).position.side==row['side'],'opponent first')
        engine=f.searchers[row['model']]
        for rep in range(2):
            for arm in ('CD' if (idx+rep)%2==0 else 'DC'):
                if time.monotonic()-start>1500 or (OUT/'STOP').exists():
                    return
                key=f'second-{gid}-{i+1}-{arm}-{rep}'
                dest=OUT/'cases'/(key+'.json')
                if not dest.exists():
                    game=prefix(log,i)
                    h=position_hash(game.position)
                    move=Move(*data[arm]['log']['moves'][i]['move'])
                    first=act(game.position,move)
                    game.push(move)
                    turns=[]
                    with f.Misty(f.binary,OUT/'logs'/(key+'.err')) as m:
                        while not adjudicate(game.position):
                            if (OUT/'STOP').exists():
                                return
                            p=game.position
                            if p.side==row['side']:
                                r=engine.search(p,max_nodes=baseline['N']).to_dict()
                                result={a:r[a] for a in ('move','value','nodes','completed_depth','seconds')}
                            else:
                                result=m.choose(p,f.TIER)
                            game.push(Move(*result['move']))
                            turns.append(result)
                    obj=game.to_dict()
                    Game.replay(obj)
                    save('cases/'+key+'.json',dict(summary=dict(game_id=gid,k=i+1,arm=arm,rep=rep,first=first,hash=h,
                        model=row['model'],side=row['side'],family=row['family'],N=baseline['N'],
                        result=obj['result']['winner']*row['side'],reason=obj['result']['reason'],
                        n=len(obj['moves'])),log=obj,turns=turns))
                results.append(read(dest)['summary'])
                sheet('second',results)
                print(key,results[-1]['result'],results[-1]['n'],flush=True)


if __name__=='__main__':
    run()
