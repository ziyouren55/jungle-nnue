"""Build a hash-only extension of the C19-C22 protection table."""
import gzip
from .control import ROOT,OUT,read,sha,write,require
from .logic import family
from ..engine.game import Game

RUNS=ROOT/'artifacts/runs'
TABLE=RUNS/'rl-c19/external/book/blocked.json'


def prepare():
    extra=OUT/'history.gz'
    stamp=OUT/'history.json'
    if stamp.exists():
        require(sha(extra)==read(stamp)['extra'],'history')
        return
    keys=set()
    def add(log):
        keys.update(family(p) for p in Game.replay(log).positions[9:])
    a=RUNS/'rl-c19/external'
    for row in read(a/'book/book.json')['games']:
        add(row['log'])
    b=RUNS/'rl-c20/20261219-v1'
    for tier in ['T100','M5','D10']:
        for row in read(a/tier/'records.json'):
            path=b/'games'/('%s-%03d.json'%(tier,row['id']))
            add(read(path)['log'] if path.exists() else read(ROOT/row['source']['path'])['data']['log'])
    for folder in ('branches','cases','supplement'):
        for p in (b/folder).glob('*.json'):
            add(read(p)['log'])
    for name in ('21/20261220-v1','21/20261220-v2','21/20261220-v3','22/20261220-v1'):
        d=RUNS/('rl-c'+name)
        if (d/'book.json').exists():
            book=read(d/'book.json')
            for row in book['rows']+book.get('holdout',[]):
                add(row['log'])
        for folder in ('games','branches','references','counter'):
            for p in (d/folder).glob('*.json'):
                add(read(p)['log'])
    write(extra,gzip.compress(b''.join(bytes.fromhex(x) for x in sorted(keys)),compresslevel=1,mtime=0))
    write(stamp,dict(extra=sha(extra),count=len(keys),table=sha(TABLE),c22_holdout=32))


def blocked():
    prepare()
    require(sha(TABLE)=='0d945cf5b38a21c121eee01313e08dc32cabc4b0451dfee16a0398ed06bbf258','old blocked')
    old=set(read(TABLE))
    raw=gzip.decompress((OUT/'history.gz').read_bytes())
    old.update(raw[i:i+32].hex() for i in range(0,len(raw),32))
    return old


if __name__=='__main__':
    prepare()
