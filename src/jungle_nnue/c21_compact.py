"""Make a small, readable C21 review archive while preserving every move."""
import hashlib
import json
import zipfile
from collections import Counter
from .c21_recheck import V2, OUT, KEYS
from . import c21 as c


def sizes():
    meta = c.read(V2 / 'archive.json')
    path = V2 / meta['file']
    c.require(c.f.sha256_file(path) == meta['sha256'], 'source archive')
    with zipfile.ZipFile(path) as z:
        counts = Counter()
        for item in z.infolist():
            counts[item.filename.split('/')[0]] += item.compress_size
    counts['ZIP'] = meta['size'] - sum(counts.values())
    return 'name,bytes,percent\n' + ''.join(
        f'{k},{v},{100*v/meta["size"]:.3f}\n' for k,v in counts.most_common())


def index(s):
    return 'abcdefg'.index(s[0]) + 7 * (int(s[1])-1)


def notation(x, initial):
    log = x['log']
    c.require(log['initial'] == initial and log['result']['winner']*x['side'] == x['result'], 'game')
    game = c.Game.replay(log)
    moves = [c.act(p,m) for p,m in zip(game.positions,game.moves)]
    decoded = [[index(m[1:3]),index(m[4:])] for m in moves]
    c.require(decoded == [m['move'] for m in log['moves']], 'notation')
    return f"{x['id']} {x['side']} {x['result']} {log['result']['reason']} {x['start']} " + ' '.join(moves)


def build():
    docs = c.f.ROOT / 'docs/experiments/rl-c21'
    files = {'original-size.csv': sizes().encode()}
    for name in ('summary.json','transitions.csv','outcomes.csv','cycles.csv','replication.csv','audit.json'):
        files[name] = (V2/name).read_bytes()
    for sub in ('expansion','recheck'):
        for name in ('plan.md','results.md'):
            files[sub+'-'+name] = (docs/sub/name).read_bytes()
    files['README.md'] = (docs/'recheck/README.md').read_bytes()
    files['recheck.csv'] = (docs/'recheck/recheck.csv').read_bytes()
    initial = c.read(V2/'games/F00.json')['log']['initial']
    files['initial.json'] = json.dumps(initial).encode()
    for base,folder,label,n in [(V2,'games','natural',120),(V2,'branches','first',232),
                                (OUT,'branches','recheck',99)]:
        lines = [notation(c.read(p), initial) for p in sorted((base/folder).glob('*.json'))]
        c.require(len(lines) == n,'game count')
        files[label+'.txt'] = ('\n'.join(lines)+'\n').encode()
    lines = ['id,ply,depth,action,sources,result']
    for p in sorted((V2/'groups').glob('*.json')):
        g = c.read(p)
        for a in g['rows']:
            lines.append(f"{a['id']},{g['ply']},{g['depth']},{a['action']},{'+'.join(a['sources'])},{a['result']}")
    files['actions.csv'] = ('\n'.join(lines)+'\n').encode()
    for key in KEYS:
        r = c.read(V2/'ranks'/(key+'.json'))
        details = [{k:x[k] for k in ('text','layers','wld','static')} for x in r['rows']]
        files['ranks/'+key+'.json'] = json.dumps(details,ensure_ascii=False).encode()
    files['checksums.sha256'] = ''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n'
                                        for k,v in sorted(files.items())).encode()
    dest = OUT/'C21-review-compact.zip'
    temp = dest.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k,v in files.items():
            z.writestr(k,v)
    with zipfile.ZipFile(temp) as z:
        c.require(z.testzip() is None and all(z.read(k)==v for k,v in files.items()),'archive')
        print([(i.filename,i.compress_size) for i in z.infolist() if i.compress_size>2000])
    temp.replace(dest)
    print(dest.stat().st_size,c.f.sha256_file(dest))


if __name__ == '__main__':
    build()
