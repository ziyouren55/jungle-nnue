"""Independent all-target replay, ordered admission and manifest verification."""
from collections import Counter
import multiprocessing as mp
import math

from jungle_nnue.c23.logic import family, pool, digest, opening
from jungle_nnue.engine.rules import initial_position, Position
from jungle_nnue.engine.verification import independent_moves, independent_outcome, independent_play
from jungle_nnue.j30_int.base import read, sha, dump, require
from jungle_nnue.j30_final.run import OUT, tasks, key, SEEDS, SEQ, CAP, MODES
from jungle_nnue.j30_final.prepare import SEGMENTS, historical


def queue_check(book,seen):
    reserved=set()
    for stage,(seed,n) in SEGMENTS.items():
        rows=book['queues'][stage]
        require(len(rows)==n,'prefix count')
        for j,r in enumerate(rows):
            g=opening(r['seed'])
            keys=[family(p) for p in g.positions[9:]]
            require([m.to_list() for m in g.moves]==r['prefix'] and r['family']==f'{seed}{j+1:04}'
                    and keys==r['keys'] and len(set(keys))==8,'prefix')
            require(all(k not in reserved and bytes.fromhex(k) not in seen for k in keys),'protected')
            reserved.update(keys)
    return reserved


def layout(plan,book,tag):
    root=OUT/'stages'/tag
    doc=read(root/'complete.json')
    if tag in SEQ:
        stage='pilot'
        mode,r=tag.split('-')
        jobs=tasks(book,stage,mode,int(r))
    else:
        stage=tag.split('-')[0]
        jobs=tasks(book,stage)
    keys=[key(plan,j,doc['width']) for j in jobs]
    require(doc['keys']==keys and len(set(keys))==len(keys) and
            doc['run_id']==plan['run_id'] and doc['stage']==stage,'job roster')
    records=[]
    ledger=[]
    for b in doc['blocks']:
        f=root/b['file']
        require(b['sha']==sha(f.read_bytes()),'bad block')
        item=read(f)
        ix=len(records)
        require(b['seconds']==item['seconds'] and b['seconds']>0 and
                item['key']==sha(dump([tag,keys[ix:ix+len(item['records'])]])),'block binding')
        ledger.extend(item['ledger'])
        for rec in item['records']:
            i=len(records)
            path=root/item['attempt']/rec['file']
            require(rec['file']==keys[i]+'.json.gz' and rec==read(path.with_suffix('.receipt')),'task receipt')
            records.append((jobs[i],path,rec,plan['run_id']))
    require(len(records)==len(keys) and doc['wall']==sum(b['seconds'] for b in doc['blocks']),'roster length')
    return records,ledger,doc


def verify_game(task):
    job,path,rec,run_id=task
    require(sha(path.read_bytes())==rec['sha'],'game digest')
    g=read(path)
    require(g['run_id']==run_id and all(g[k]==v for k,v in job.items()),'game binding')
    stage=g['stage']
    pilot=stage=='pilot'
    p=initial_position().to_dict()
    for xy in g['prefix']:
        p=independent_play(p,xy)
    moves=list(g['prefix'])
    checkpoints={}
    for i,t in enumerate(g['turns']):
        if stage=='holdout' and p['ply'] in (18,60,120):
            checkpoints[p['ply']]=p
        if stage=='replay':
            require(t['LOCAL']['side']==t['B']['side']==p['side'] and
                    tuple(t['LOCAL']['move']) in independent_moves(p),'historical alternative')
            t=t['B']
        actor=(g['mode'] if pilot else 'B' if stage in ('holdout','replay')
               else 'LOCAL' if p['side']==g['side'] else 'B')
        require(t['actor']==actor and t['side']==p['side'] and t['move']==t['pv'][0]
                and 0<t['nodes']<=(2_000_000 if stage=='clock' else CAP) and
                t['depth']>0 and t['reason'] in ('node_budget','max_depth','time_budget','proven_win','proven_loss')
                and (stage=='clock' or t['reason']!='time_budget') and math.isfinite(t['v'])
                and t['seconds']>0 and t['wall']>0,'decision fields')
        if pilot and i==0:
            require(g['reject']==(abs(t['v'])>.85),'first search cutoff')
            if g['reject']:
                require(len(g['turns'])==1 and tuple(t['move']) in independent_moves(p),'bad rejection')
                break
        moves.append(t['move'])
        p=independent_play(p,t['move'])
    end=independent_outcome(p)
    require(end==g['end'],'independent adjudication')
    if stage=='holdout':
        if p['ply']==120 and end is None:
            checkpoints[120]=p
        require((end or p['ply']==120) and len(g['samples'])==2*len(checkpoints),'short trajectory')
        require({(s['seed'],s['ply']) for s in g['samples']}==
                {(k,j) for k in SEEDS for j in checkpoints},'anchor coverage')
        for s in g['samples']:
            require(s['position']==checkpoints[s['ply']] and s['key']==family(Position.from_dict(s['position'])),
                    'anchor state')
            for a in [s['one'],s['extra']]:
                if a:
                    require(a['LOCAL']['signature']==a['sim_hash'] and
                            all(tuple(a[m]['move']) in independent_moves(s['position']) for m in MODES),'holdout')
    elif stage=='replay':
        require(end,'unfinished archive')
    else:
        require(g['moves']==moves and g['reject']==(end is None) and (end or pilot),'raw moves')
        expected=None if not end else 'LDW'[1+g['side']*end['winner']]
        require(g['result']==expected,'candidate color')
    result=dict(plies=len(moves),checked=len(g['turns']))
    if pilot:
        roots,exclusions=pool(g)
        result.update(roots=[(r['key'],r['id'],r['ply'],r['q'],r['z']) for r in roots],
                      excluded=exclusions,first=g['reject'],family=g['family'])
    return result


def verify_admission(rows,ledger,reserved,historic):
    seen=set()
    totals=Counter()
    require(len(rows)==512 and len(ledger)==256,'pilot count')
    for idx,d in enumerate(ledger):
        decisions=[]
        new=set()
        for i,row in enumerate(rows[2*idx:2*idx+2]):
            require(row['family']==d['family'],'order')
            roots=row['roots']
            keep=[x for x in roots if x[0] not in seen]
            collision=any(j>16 and (k in reserved or bytes.fromhex(k) in historic) for k,_,j,_,_ in roots)
            why=('imbalance' if row['first'] else 'protected_root' if collision
                 else 'too_few' if len(keep)<16 else 'accepted')
            line=d['lines'][i]
            require((line['reason'],line['eligible'],line['seed'])==(why,len(keep),SEEDS[i]),'admission')
            totals.update(row['excluded'])
            totals.update(dict(previous=len(roots)-len(keep),eligible=len(keep),pool=len(roots)))
            chosen=sorted(keep,key=lambda x:(digest(f"20261223|train|{row['family']}|{x[1]}"),x[2],x[1]))[:16]
            expected=[(r['key'],r['id'],r['ply'],r['q'],r['z']) for r in line['rows']]
            require(expected==(chosen if d['accepted'] else []),'slot ranking')
            decisions.append(why)
            new.update(x[0] for x in keep)
        require(d['accepted']==(decisions==['accepted','accepted']),'pair')
        if d['accepted']:
            seen.update(new)
    return dict(totals)


def verify_all(plan,book,tags,seen,reserved):
    checks={}
    with mp.get_context('spawn').Pool(8) as workers:
        for tag in tags:
            data,ledger,doc=layout(plan,book,tag)
            rows=workers.map(verify_game,data,chunksize=3)
            info=dict(tasks=len(rows),decisions=sum(r['checked'] for r in rows),wall=doc['wall'])
            if tag in SEQ:
                info['admission']=verify_admission(rows,ledger,reserved,seen)
            checks[tag]=info
            print('independent',tag,len(rows),flush=True)
    return checks

