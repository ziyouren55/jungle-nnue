"""Offline shadow decisions only. Evaluate both archived games to normal termination."""
from study import *
from jungle_nnue.c23.logic import pool,slots
from jungle_nnue.engine.rules import legal_moves,adjudicate
from jungle_nnue.engine.verification import independent_play,independent_outcome
import tempfile,gzip
from time import perf_counter as tick

def first_hits(row,protected,hist,totals):
    game=initial_position()
    for xy in row['prefix']:
        game=play(game,Move(*xy))
    seen=set()
    rootkeys=[]
    hits=set()
    first=None
    if row['reject']:
        require(abs(row['turns'][0]['v'])>.85 and len(row['turns'])==1,'first rejection')
        return [],None,set()
    for i,t in enumerate(row['turns']):
        if min(400-game.ply,200-game.no_capture)>=20 and len(legal_moves(game))>=2:
            key=family(game)
            if key not in seen:
                seen.add(key)
                rootkeys.append(key)
                if game.ply>16:
                    if key in hist:hits.add(key)
                    if (key in hits or key in protected) and first is None:first=i
        game=play(game,Move(*t['move']))
    require(adjudicate(game).to_dict()==row['end'],'end')
    return rootkeys,first,hits

def check(original,book,history):
    base=OLD if original else W
    tag='LOCAL-1'
    j.OUT=base
    root=base/'stages'/tag
    comp=read(root/'complete.json')
    ledger=[x for b in comp['blocks'] for x in read(root/b['file'])['ledger']]
    protected={k for group in book['queues'].values() for x in group for k in x['keys']}
    hist=j.History(history)
    seen=set()
    shadow=set()
    totals=Counter()
    times=Counter()
    result=[]
    gs=j.records(tag)
    with tempfile.TemporaryDirectory(dir=W) as temp:
        dest=Path(temp)/'sample.gz'
        for i,r in enumerate(ledger):
            pair=[next(gs),next(gs)]
            require([v['seed'] for v in pair]==list(SEEDS) and all(v['family']==r['family'] for v in pair),'lines')
            before=len(seen)
            first=[]
            reasons=[]
            keys=set()
            hh=set()
            eligible=[]
            rec=[]
            for line,v in zip(r['lines'],pair,strict=True):
                a=tick()
                p=initial_position().to_dict()
                for xy in v['moves']:p=independent_play(p,xy)
                require(independent_outcome(p)==v['end'],'independent result')
                times['rule_replay']+=tick()-a
                a=tick()
                data=gzip.compress(dump(v),compresslevel=3,mtime=0)
                b=tick()
                atomic(dest,data)
                c=tick()
                require(read(dest)==v,'record recovery')
                times['compression_and_json']+=b-a
                times['atomic_write']+=c-b
                times['read_back']+=tick()-c
                a=tick()
                expected,_=pool(v)
                times['pool_with_rule_replay']+=tick()-a
                a=tick()
                ids,alert,hits=first_hits(v,protected,hist,totals)
                times['shadow_check_with_replay']+=tick()-a
                require(ids==[x['key'] for x in expected],'eligibility sequence')
                first.append(alert)
                hh.update(hits)
                a=tick()
                keep=[x for x in expected if x['key'] not in shadow]
                why='imbalance' if v['reject'] else 'protected_root' if alert is not None else 'too_few' if len(keep)<16 else 'accepted'
                reasons.append(why)
                require(why==line['reason'] and len(keep)==line['eligible'],'failure reason')
                eligible.append(keep)
                keys.update(x['key'] for x in keep)
                times['dedup']+=tick()-a
                stamp=[t['wall'] for t in v['turns']]
                rec.append(dict(seed=v['seed'],first=None if alert is None else alert+16,
                                elapsed=sum(stamp),remaining=sum(stamp[alert:]) if alert is not None else 0,
                                steps=len(stamp)))
            flag=any(k is not None for k in first)
            accept=set(reasons)=={'accepted'}
            require(len(hh)==r['history_hits'] and accept==r['accepted'],'pair or protection')
            a=tick()
            for line,keep in zip(r['lines'],eligible):
                chosen=slots(keep,'train')[0] if accept else []
                require(chosen==line['rows'],'selected slot')
            times['sampling']+=tick()-a
            a=tick()
            if accept:shadow.update(keys)
            times['shadow_seen_commit']+=tick()-a
            a=tick()
            exact=j.extraction(pair,protected,seen,hist)[0]
            times['full_production_filter']+=tick()-a
            require(exact==r and shadow==seen and (not flag or (not accept and len(seen)==before)),'subsequent seen')
            elapsed=sum(x['elapsed'] for x in rec)
            saved=rec[0]['remaining']+rec[1]['elapsed'] if first[0] is not None else rec[1]['remaining']
            totals.update(dict(families=1,accepted=int(accept),protected=int(flag),work=elapsed,steps=sum(x['steps'] for x in rec),
                               max_saved=saved,independent_game_saved=sum(x['remaining'] for x in rec)))
            result.append(dict(family=r['family'],flag=flag,accepted=accept,lines=rec,seen=len(seen),reasons=reasons))
    require(next(gs,None) is None and len(result)==256,'complete')
    if original:
        profile=read(HOST/'reject-opportunity.json')
        require(abs(profile['optimistic_seconds']-totals['max_saved'])<1e-6,'opportunity')
    return dict(summary=dict(totals,misses=0,false_positives=0,rows_per_line=totals['accepted']*16,
                     max_fraction=totals['max_saved']/totals['work'],seen=sha(dump(sorted(seen)))),
                serial_profile_seconds=times,rows=result)

if __name__=='__main__':
    import gc
    for old in (True,False):
        j.OUT=OLD
        if old:
            book=read(OLD/'book.json.gz')
            seen=historical()
        else:
            book=read(W/'book.json.gz')
            seen,epoch=dispatch.history([HOST/'issue/reserved.bin'])
            require(epoch==read(W/'pilot-binding.json')['epoch'],'protection epoch')
        result=check(old,book,seen)
        path=W/('shadow-old.json' if old else 'shadow-new.json')
        if path.exists():
            require(read(path)['summary']==result['summary'],'result drift')
        else:seal(path,result)
        print(path.name,result['summary'],flush=True)
        del seen
        gc.collect()

