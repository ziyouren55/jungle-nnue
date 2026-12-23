"""Local J31 issue ledger. Register the qualified private queue, never training data."""
from pathlib import Path
import json,sqlite3,sys,zipfile
import itertools

def require(ok,message):
    if not ok:raise ValueError(message)

def register(db,batch,release,queue,jobs):
    db.execute('BEGIN IMMEDIATE')
    try:
        db.execute('CREATE TABLE IF NOT EXISTS issued (id TEXT PRIMARY KEY, batch TEXT NOT NULL, release TEXT NOT NULL, queue TEXT NOT NULL, job TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS reserved (key TEXT PRIMARY KEY, owner TEXT NOT NULL)')
        n=0
        for key,digest,keys in jobs:
            row=(key,batch,release,queue,digest)
            got=db.execute('SELECT * FROM issued WHERE id=?',(key,)).fetchone()
            if got is not None:
                require(got==row,'job conflict '+key)
                require({v[0] for v in db.execute('SELECT key FROM reserved WHERE owner=?',(key,))}==set(keys),'reservation')
                continue
            db.execute('INSERT INTO issued VALUES (?,?,?,?,?)',row)
            db.executemany('INSERT INTO reserved VALUES (?,?)',[(k,key) for k in keys])
            n+=1
        db.commit()
        return n
    except BaseException:
        db.rollback()
        raise

def main(run):
    from jungle_nnue.c23.logic import opening,family
    from jungle_nnue.engine.verification import independent_play,independent_outcome
    from jungle_nnue.engine.rules import initial_position
    from jungle_nnue.j30_final.run import records
    from jungle_nnue.j30_int.base import seal,read,sha,dump
    host=run/'host'
    p=run/'issue'
    release=read(host/'release.json')['release']
    queue=sha((p/'candidate.json').read_bytes())
    info=read(p/'detached-check.json')
    z=p/'G1-M4-start.zip'
    require(info['zip']==sha(z.read_bytes()) and info['candidate']==queue and info['standalone_wsl_scalar']
            and info['release']==release and 'TRANSFER TO MAC' in (run/'prepare.log').read_text(),'not released')
    with zipfile.ZipFile(z) as pack:
        require(pack.testzip() is None and len(set(pack.namelist()))==len(pack.namelist()),'ZIP')
        def load(k):
            return pack.read('G1-Mac/'+k)
        require(sha(load('manifest.json'))==release and sha(load('candidate.json'))==queue,'header')
        files=json.loads(load('manifest.json'))
        require(all(sha(load(k))==v for k,v in files.items()),'member')
        jobs=json.loads(load('candidate.json'))['jobs']
        cases=json.loads(load('wsl-games.json'))
    require(len(cases)==4 and len(jobs)==info['jobs']==64,'coverage')
    for g,r in zip(cases,itertools.islice(records('LOCAL-1'),4),strict=True):
        pos=initial_position().to_dict()
        for xy in g['moves']:pos=independent_play(pos,xy)
        require(independent_outcome(pos)==g['end'],'game result')
        require(all(g[k]==r[k] for k in ('moves','end','prefix','family','seed','reject')) and
                g['turns']==[{k:v for k,v in t.items() if k not in ('seconds','wall')} for t in r['turns']],'canary mismatch')
    rows=[]
    for i,x in enumerate(jobs,1):
        prefix=opening(x['seed'])
        require(x['id']==f'310401{i:04}' and x['prefix']==[m.to_list() for m in prefix.moves],'job')
        keys=[family(p) for p in prefix.positions[9:]]
        rows.append((x['id'],sha(dump(x)),keys))
    blob=b''.join(sorted(bytes.fromhex(k) for _,_,keys in rows for k in keys))
    require(blob==(p/'reserved.bin').read_bytes() and len(blob)==512*32,'reserved')
    with sqlite3.connect(run.parent/'issues.sqlite3') as db:
        count=register(db,run.name,release,queue,rows)
    record=dict(checked_games=len(cases),decisions=sum(len(x['turns']) for x in cases),
                release=release,queue=queue,jobs=len(jobs),keys=512,zip=info['zip'])
    seal(run/'dispatch-check.json',record)
    print('new reservations',count,record)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
