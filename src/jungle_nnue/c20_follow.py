"""Post hoc T100 contrasts. No entry here is part of the main sample."""
import time
from .c20_history import OUT, f, e, read, save, sheet, require, Game, position_hash, Move, adjudicate, act
from .c19_cycle_probe import prefix


def run():
    e.setup()
    results=[]
    for gid,k,arms in [('T100-212',113,'CD'),('T100-120',333,'OAC')]:
        data={a:read(OUT/'branches'/f'{gid}-{a}.json') for a in arms}
        baseline=data[arms[0]]
        log=baseline['log']
        require(all(x['log']['moves'][:k-1]==log['moves'][:k-1] for x in data.values()),'prefix')
        model=baseline['row']['model']
        engine=f.searchers[model]
        for rep in range(2):
            for arm in (arms if rep==0 else arms[::-1]):
                key=f'{gid}-{k}-{arm}-{rep}'
                dest=OUT/'supplement'/(key+'.json')
                if not dest.exists():
                    game=prefix(log,k-1)
                    h=position_hash(game.position)
                    move=Move(*data[arm]['log']['moves'][k-1]['move'])
                    first=act(game.position,move)
                    game.push(move)
                    turns=[]
                    with f.Misty(f.binary,OUT/'logs'/(key+'.err')) as m:
                        while not adjudicate(game.position):
                            if (OUT/'STOP').exists():
                                return
                            p=game.position
                            if p.side==1:
                                r=engine.search(p,max_nodes=baseline['N']).to_dict()
                                result={a:r[a] for a in ('move','value','nodes','completed_depth','seconds')}
                            else:
                                result=m.choose(p,f.TIER)
                            game.push(Move(*result['move']))
                            turns.append(result)
                    obj=game.to_dict()
                    Game.replay(obj)
                    save('supplement/'+key+'.json',dict(summary=dict(key=key,k=k,first=first,hash=h,
                        model=model,N=baseline['N'],result=obj['result']['winner'],reason=obj['result']['reason'],
                        n=len(obj['moves'])),log=obj,turns=turns))
                results.append(read(dest)['summary'])
                print(results[-1],flush=True)
    sheet('supplement',results)


if __name__=='__main__':
    run()
