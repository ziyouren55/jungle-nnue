"""Freeze historical exclusions and disjoint, reproducible 16-ply prefixes."""
from pathlib import Path
from collections import Counter
import hashlib
import os
import random

from jungle_nnue.engine.rules import Move, initial_position, _play_legal, adjudicate
from jungle_nnue.c23.logic import family, opening
from jungle_nnue.j30.benchmark import NIGHT, OLD
from jungle_nnue.j30_int.base import ROOT, REF, read, seal, sha, dump, require, atomic

OUT = Path(os.environ.get('J30_FINAL_OUT', ROOT/'artifacts/runs/rl-j30-final/20261223-v1'))
LOCK = 'c227ca8b3c24088891fc3c890db3fbbecbcfee753de15821c5bffe3b116e93be'
SEGMENTS = dict(holdout=(302351,256), pilot=(302352,256), fixed=(302353,512),
                clock=(302354,256), calibration=(302356,16), smoke=(302357,12))


def historical():
    source = NIGHT/'protected.bin'
    require(sha(source.read_bytes()) == LOCK, 'night history')
    seen = set()
    for f in [source, OUT/'additional.bin']:
        with f.open('rb') as stream:
            while buf := stream.read(32*65536):
                require(len(buf)%32 == 0,'history alignment')
                seen.update(buf[i:i+32] for i in range(0,len(buf),32))
    return seen


def collect():
    book = NIGHT/'book.gz'
    audit = read(NIGHT/'history-audit.json')
    require(sha(book.read_bytes()) == audit['book'] and audit['protected_sha'] == LOCK,'night binding')
    more = {bytes.fromhex(k) for group in read(book)['queues'].values() for r in group for k in r['keys']}
    ledger, counts = [], Counter()
    def add(moves):
        p = initial_position()
        if isinstance(moves,str):
            require(len(moves)%2 == 0, 'truncated notation')
            moves = zip([ord(a)-33 for a in moves[::2]], [ord(a)-33 for a in moves[1::2]])
        for xy in moves:
            p = _play_legal(p,Move(*xy))
            if p.ply >= 9:
                more.add(bytes.fromhex(family(p)))
        return p
    for r in REF['roots']:
        add(r['moves'])
    for origin in ['night','nodes','cycle','recheck','audit']:
        home = NIGHT if origin=='night' else ROOT/f'artifacts/runs/rl-j30-{origin}/20261223-v1'
        files = sorted(home.glob('cross-*.json.gz') if origin=='audit' else (home/'raw').rglob('*.gz'))
        require(len(files) == dict(night=5184,nodes=256,cycle=1232,recheck=44,audit=8)[origin],origin)
        for p in files:
            h = sha(p.read_bytes())
            if origin!='audit':
                rec = read(p.with_suffix('.json' if origin in ('cycle','recheck') else '.receipt'))
                require(rec['sha']==h,p)
            x = read(p)
            end = adjudicate(add(x['moves']))
            require((end.to_dict() if end else None)==x['end'],p)
            ledger.append([str(p.relative_to(ROOT)),h])
            counts[origin] += 1
    blob = b''.join(sorted(more))
    atomic(OUT/'additional.bin',blob)
    seal(OUT/'sources.json.gz',ledger)
    seal(OUT/'protection.json',dict(prior=LOCK,prior_size=audit['protected'],extra=sha(blob),counts=counts,
                                    additional=len(more),ledger=sha(dump(ledger)),night_book=audit['book']))


def freeze():
    if not (OUT/'protection.json').exists():
        collect()
    require(sha((OUT/'additional.bin').read_bytes()) == read(OUT/'protection.json')['extra'], 'extra history')
    seen=historical()
    start=len(seen)
    queues, rejected={},[]
    for name,(seed,size) in SEGMENTS.items():
        rng=random.Random(seed)
        rows=[]
        while len(rows)<size:
            draw=rng.getrandbits(63)
            g=opening(draw)
            keys=[] if g is None else [family(p) for p in g.positions[9:]]
            if not keys or len(set(keys))!=8 or any(bytes.fromhex(k) in seen for k in keys):
                rejected.append([name,draw,'terminal' if not keys else 'duplicate_or_protected'])
                continue
            seen.update(bytes.fromhex(k) for k in keys)
            rows.append(dict(family=f'{seed}{len(rows)+1:04}',seed=draw,keys=keys,
                             prefix=[m.to_list() for m in g.moves]))
        queues[name]=rows
        print(name,len(rows),flush=True)
    records=[]
    for row in read(OLD/'admission.json')['ledger'][:24]:
        for key,h in zip(row['keys'],row['hashes']):
            f=OLD/'raw/train'/(key+'.json.gz')
            require(sha(f.read_bytes())==h,'C28 archive')
            x=read(f)
            require(x['family']==row['family'] and not x['reject'] and x['nodes']==8192,'C28 game')
            records.append(dict(family=x['family'],line=x['seed'],key=key,sha=h,prefix=x['prefix']))
    require(len(records)==48,'replay count')
    seal(OUT/'book.json.gz',dict(queues=queues,rejected=rejected,historical=start,replay=records))
    print('protected',start,'rejected',len(rejected))


if __name__ == '__main__':
    freeze()

