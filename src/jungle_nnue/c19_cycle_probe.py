"""C19 historical queries and short live branches. Run as a module."""
import time

from .c19_external import BASE, checked, f, read

CASES = [('M5', 56, [76, 156, 236, 264, 268, 272]),
         ('M5', 17, [43, 119, 179, 191, 195]),
         ('T100', 212, [104, 184, 264, 296, 300, 303])]


def prefix(log, n):
    game = f.Game(f.Position.from_dict(log['initial']))
    for row in log['moves'][:n]:
        game.push(f.Move(*row['move']))
    if game.to_dict()['moves'] != log['moves'][:n]:
        raise ValueError('history mismatch')
    return game


def run():
    folder = BASE/'cycles'/str(time.time_ns())
    folder.mkdir(parents=True)
    print(folder, flush=True)
    binary = checked(f.BINARY)
    with f.TeacherSession(f.DROOT, f.TEACHER, folder/'cuda', time.perf_counter()+600) as teacher:
        def ask(game, key, visits):
            req = f.request_for(game.to_dict(), key, visits)
            answer = teacher.ask(req, independent=True)
            f._write(folder/(key+'.json'), dict(request=req, answer=answer))
            return answer['chosen_move']

        for tier, number, starts in CASES:
            name = f'{tier}-{number}'
            path = BASE/tier/f'game-{number:03}.json'
            g = read(path)['data']
            log = g['log']
            f.Game.replay(log)
            indices = sorted({i+j for i in starts for j in range(4) if i+j <= starts[-1]})
            for i in indices:
                game = prefix(log, i)
                for v in (10, 64):
                    ask(game, f'{name}-{i}-{v}', v)
            game = prefix(log, starts[0])
            branch = []
            limits = f.TIER if tier == 'T100' else dict(depth=24, movetime=30000, nodes=5000000)
            with f.Misty(binary, folder/(name+'.stderr')) as m:
                for j in range(8):
                    if f.adjudicate(game.position) is not None:
                        break
                    if g['sides'][int(game.position.side == -1)] == 'misty':
                        result = m.choose(game.position, limits)
                        move = result['move']
                    else:
                        move = ask(game, f'{name}-live-{j}', 64)
                        result = dict(move=move)
                    branch.append(result)
                    if move is None:
                        break
                    game.push(f.Move(*move))
            f._write(folder/(name+'-branch.json'), dict(branch=branch, log=game.to_dict(),
                     source=f.sha256_file(path), build=f.sha256_file(f.BUILD), limits=limits))
            print(name, [r['move'] for r in branch], flush=True)


if __name__ == '__main__':
    run()
