"""Single post-hoc T100 follow-up from the saved eight-ply branch."""
import time
from .c19_cycle_probe import BASE, checked, f, read


def run():
    source = BASE/'cycles/1797608374017714857/T100-212-branch.json'
    game = f.Game.replay(read(source)['log'])
    folder = BASE/'cycles'/f'follow-{time.time_ns()}'
    folder.mkdir()
    print(folder, flush=True)
    with f.TeacherSession(f.DROOT, f.TEACHER, folder/'cuda', time.perf_counter()+300) as teacher, \
            f.Misty(checked(f.BINARY), folder/'misty.stderr') as m:
        while f.adjudicate(game.position) is None:
            key = f'follow-{game.position.ply+1}'
            if game.position.side == 1:
                req = f.request_for(game.to_dict(), key, 64)
                result = teacher.ask(req, independent=True)
                move = result['chosen_move']
            else:
                result = m.choose(game.position, f.TIER)
                move = result['move']
            f._write(folder/(key+'.json'), result)
            if move is None:
                print('surrender')
                break
            game.push(f.Move(*move))
    f.Game.replay(game.to_dict())
    f._write(folder/'final.json', game.to_dict())
    print(game.position.ply, game.to_dict()['result'])


if __name__ == '__main__':
    run()
