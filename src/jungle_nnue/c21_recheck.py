"""Recheck fixed C21 expansion moves with live Misty replies."""
import fcntl
import json
import subprocess
import time

from . import c21 as c

V2 = c.OUT.parent / '20261220-v2'
OUT = V2.parent / '20261220-v3'
KEYS = 'F06 F16 F30 F81 F113 F23 F31 F41 F50'.split()


def tasks():
    rows = {r['id']: r for r in c.read(V2 / 'book.json')['rows']}
    for key in KEYS:
        g = c.read(V2 / 'groups' / (key + '.json'))
        log = c.prefix(c.read(V2 / 'games' / (key + '.json'))['log'], g['ply']).to_dict()
        c.require(c.position_hash(c.Game.replay(log).position) == g['hash'], 'root')
        for a in g['rows']:
            yield rows[key], log, a


def run():
    c.OUT = OUT
    b = c.e.setup()
    old = c.read(V2 / 'manifest.json')
    for k in ('models','library','misty','identities','build','t100'):
        c.require(json.loads(json.dumps(b[k])) == old['binding'][k], k)
    jobs = list(tasks())
    c.require(len(jobs) == 33 and c.BUDGET == old['budget'], 'schedule')
    stamp = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                 previous=old['revision'], jobs=c.digest(json.dumps(jobs, sort_keys=True)))
    if (OUT / 'manifest.json').exists():
        c.require(c.read(OUT / 'manifest.json') == stamp, 'resume')
    c.save('manifest.json', stamp)
    elapsed = c.read(OUT / 'clock.json')['seconds'] if (OUT / 'clock.json').exists() else 0
    c.start = time.monotonic() - elapsed
    c.deadline = c.start + 5400
    results = []
    for i in range(1, 4):
        for row, log, a in sorted(jobs, key=lambda j: c.digest(str(i) + j[2]['id'])):
            name = str(i) + '-' + a['id']
            x = c.once('branches/' + name + '.json', lambda: c.play(row, log, name, a['move']))
            game = c.Game.replay(x['log'])
            n = len(log['moves'])
            c.require(x['log']['moves'][:n] == log['moves'] and game.moves[n].to_list() == a['move']
                      and x['result'] == x['log']['result']['winner'] * row['side'], 'handoff')
            for j, turn in enumerate(x['turns']):
                actor = 'forced' if j == 0 else ('T100' if j % 2 else 'H0')
                c.require(turn['actor'] == actor and turn['move'] == game.moves[n+j].to_list(), 'policy')
            c.require(len(game.moves) == n + len(x['turns']), 'length')
            results.append(dict(id=a['id'], round=i, original=a['result'], sources=a['sources'],
                                action=a['action'], result=x['result'], reason=x['log']['result']['reason'],
                                path=c.digest(json.dumps(x['log']['moves']))))
            print(name, x['result'], flush=True)
    c.save('recheck.json', results)
    print('FINISHED', len(results), time.monotonic() - c.start)


if __name__ == '__main__':
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    with (OUT / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
