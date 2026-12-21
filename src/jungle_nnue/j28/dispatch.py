"""Bounded process queues, atomic receipts and isolated speed probes."""
import math
import multiprocessing as mp
import os
import resource
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from ..c23.logic import digest
from ..c24.match import vs_misty
from .common import (ctl,jobs,read,write,sha,OUT,require,fingerprint,Path,lock,check,mark,
                     CFG,SEEDS,STAGES,spec,shutil)


def hardware():
    cpus={}
    for c in sorted(os.sched_getaffinity(0)):
        p=Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list')
        cpus.setdefault(p.read_text().strip() if p.exists() else str(c),c)
    q=Path('/sys/fs/cgroup/cpu.max')
    quota=q.read_text().strip() if q.exists() else None
    cores=list(cpus.values())
    if quota and not quota.startswith('max'):
        a,b=map(int,quota.split())
        cores=cores[:max(1,a//b)]
    return dict(cores=cores,siblings=cpus,quota=quota,temperatures=temps(),free=shutil.disk_usage(OUT).free,
                memory=Path('/proc/meminfo').read_text().splitlines()[:3])


def temps():
    return {str(p):p.read_text().strip() for p in Path('/sys/class/thermal').glob('thermal_zone*/temp') if os.access(p,os.R_OK)}


def measure(x):
    stable=[]
    seconds=[0.,0.]
    for t in x['turns']:
        stable.append([t[k] for k in ('move','nodes','completed_depth','score_cp')] if t.get('actor')=='Misty'
            else [t[k] for k in ('move','nodes','depth','v','kind','pv')])
        seconds[int(t['side']!=x['side'])]+=t['seconds']
    return dict(sig=fingerprint([x['moves'],x['end'],x['result'],stable]),seconds=x['seconds'],plies=len(x['moves']),
                nodes=sum(t['nodes'] for t in x['turns']),search_s=seconds,other_s=x['seconds']-sum(seconds))


def work(j):
    p=jobs.path(j)
    receipt=p.with_suffix('.receipt')
    if receipt.exists():
        r=read(receipt)
        require(sha(p)==r['sha'] and r['key']==j['key'],'bad receipt')
        return r
    if time.monotonic()>=jobs.deadline or ctl.STOP.exists():
        return None
    t=time.monotonic()
    if j['stage']=='fork':
        from .fork import branch
        h=branch(j)
    else:
        h=(vs_misty if j['pair'].endswith('-Misty') else jobs.play)(j)
    if not h:
        return None
    require(sha(p)==h,'worker write')
    x=jobs.get(p)
    require(all(j[k]==x[k] for k in j),'raw binding')
    stats=measure(x) if j['stage'] not in ('train','fork') else {}
    r=dict(key=j['key'],sha=h,size=p.stat().st_size,wall=time.monotonic()-t,
           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**stats)
    write(receipt,r)
    return r


class Queue:
    def __init__(self,models,n,limit=82800):
        self.limit=limit
        self.cpus=hardware()['cores'][:n]
        self.n=len(self.cpus)
        self.models=models
        self.open()

    def open(self):
        self.pool=ProcessPoolExecutor(self.n,mp_context=mp.get_context('spawn'),initializer=jobs.init,
             initargs=(self.models,self.cpus,time.monotonic()+self.limit-ctl.elapsed()))

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)

    def batch(self,items,callback=None):
        todo=items[::-1]
        fs={}
        results={}
        attempts=Counter(k for k,_ in ctl.s['failed_jobs'])
        while fs or todo:
            check(self.limit)
            while todo and len(fs)<3*self.n:
                j=todo.pop()
                fs[self.pool.submit(work,j)]=j
            done,_=wait(fs,timeout=20,return_when=FIRST_COMPLETED)
            for f in done:
                j=fs.pop(f)
                k=j['key']
                try:
                    r=f.result()
                except (OSError,RuntimeError) as exc:
                    attempts[k]+=1
                    ctl.s['failed_jobs'].append([k,str(exc)[:160]])
                    ctl.tick()
                    if attempts[k]>2 or j['stage'].startswith('speed'):
                        raise
                    ctl.s['retry_count']+=1
                    todo.append(j)
                    continue
                if not r:
                    ctl.check()
                    raise TimeoutError('queue expired')
                results[k]=r
                if callback:
                    callback(j,r)
        return [results[j['key']] for j in items]


def tasks(rows,tier,nodes,pairs,tag,external=False,seeds=SEEDS):
    out=[]
    for r in rows:
        for pair in pairs:
            for s in ([0] if pair=='H0-Misty' else seeds):
                for side in (1,-1):
                    out.append(jobs.task(r,tier,nodes,tag,s,pair,side))
    return sorted(out,key=lambda j:digest(j['key']))


def timetable(book,profile=None):
    if profile is None:
        x=book['optional27external']
        i=book['optional27internal']
        return dict(c27external=(x,21194,['B6-Misty','B3-Misty']),
                    c27main=(i[:64],3072,['B2-B1','B3-B1','B4-B1','B5-B2','B6-B3','B7-B4']),
                    c27extra=(i[64:],3072,['B6-B3']))
    return dict(external=(book['external'][:profile['N']],21194,[a+'-Misty' for a in 'DWUT']+['H0-Misty']),
                main=(book['internal'][:profile['low']],3072,CFG['pairs']),
                standard=(book['internal'][:profile['high']],21194,CFG['pairs']))


def blocks(tier,args,tag):
    rows,n,pairs=args
    return [tasks(rows[i:i+16],tier,n,pairs,tag) for i in range(0,len(rows),16)]


def matches(table,models,limit,tag,policy):
    for tier,args in table.items():
        group=blocks(tier,args,tag)
        arm='external' if tier.endswith('external') else 'standard' if tier=='standard' else 'main'
        n,roll=policy[arm]['n'],policy[arm]['rolling']
        begin=mark(tier,0)
        p=OUT/(tier+'-time.json')
        def file(i):
            return OUT/'blocks'/f'{tier}-{i:02}.json'
        remaining={}
        lookup={}
        for i,g in enumerate(group):
            if file(i).exists():
                require(read(file(i))==[[j['key'],sha(jobs.path(j))] for j in g],'block')
            else:
                remaining[i]=len(g)
                lookup.update({j['key']:i for j in g})
        def complete(job,r):
            i=lookup[job['key']]
            remaining[i]-=1
            if remaining[i]==0:
                g=group[i]
                lock(file(i),[[j['key'],read(jobs.path(j).with_suffix('.receipt'))['sha']] for j in g])
                ctl.s['complete'][tier]=sum(len(b) for idx,b in enumerate(group) if not remaining.get(idx))
                ctl.tick(f'{tier} 区块 {i+1}/{len(group)} 完整',file(i))
        if remaining:
            ctl.tick(f'{tier} 赛程开始',pending_job=tier)
            q=Queue(models,n,limit)
            try:
                parts=[g for i,g in enumerate(group) if i in remaining]
                for items in ([sum(parts,[])] if roll else parts):
                    q.batch(items,complete)
            finally:
                q.close()
        if not p.exists():
            write(p,[ctl.elapsed()-begin,n,len(group[0])])
        ctl.tick(tier+' 完成',p)


def summary(rs,dt):
    def dist(k):
        a=sorted(r[k] for r in rs)
        return [a[math.ceil(p*len(a))-1] for p in (.5,.9,.99)]
    return dict(wall=dt,per=dt/len(rs),games_hour=3600*len(rs)/dt,nps=sum(r['nodes'] for r in rs)/dt,
                peak_worker_kib=max(r['peak_kib'] for r in rs),seconds=dist('seconds'),plies=dist('plies'),
                search=[sum(r['search_s'][i] for r in rs) for i in (0,1)],other=sum(r['other_s'] for r in rs),
                overhead=sum(r['wall']-r['seconds'] for r in rs),temperatures=temps(),bytes=sum(r['size'] for r in rs))


def speed(book):
    p=OUT/'speed.json'
    if p.exists():
        return read(p)['policy']
    end=mark('speed',2400)
    hw=hardware()
    size=len(hw['cores'])
    log={}
    policy={}
    def trial(name,n,roll,reverse):
        ext=name=='external'
        high=name=='standard'
        rows=book['timing'][0:24] if ext else book['timing'][56:64] if high else book['timing'][24:56]
        label=f'speed-{name}-{n}-{int(roll)}-{int(reverse)}'
        path=OUT/'timings'/(label+'.json')
        if path.exists():
            return read(path)
        check(end)
        ctl.tick('计时 '+label)
        t=time.monotonic()
        q=Queue(spec(),n,end)
        runs=[]
        try:
            worklist=[tasks(rows[i:i+16],label,21194 if ext or high else 3072,
                    ['H0-Misty' if ext else 'G1-H0'],ctl.PROTOCOL,seeds=[2521]) for i in range(0,len(rows),16)]
            for batch in worklist:
                batch.sort(key=lambda j:digest(str((j['family'],j['side']))))
            if reverse:
                worklist=[g[::-1] for g in worklist[::-1]]
            for batch in ([sum(worklist,[])] if roll else worklist):
                runs+=q.batch(batch)
        finally:
            q.close()
        rec=dict(stats=summary(runs,time.monotonic()-t),signatures=sorted(r['sig'] for r in runs))
        write(path,rec)
        return rec
    for name,old in [('external',8),('main',10),('standard',10)]:
        base=min(size,old)
        default=dict(n=base,rolling=False)
        policy[name]=default
        configs=[(base,False)]+[(n,True) for n in (8,10,12) if old<=n<=size]
        if name=='standard':
            pick=policy['main']
            configs=[(base,False)]+([(pick['n'],True)] if pick['rolling'] else [])
        outcome={}
        for n,roll in configs:
            try:
                vals=[trial(name,n,roll,r) for r in ([False] if name=='standard' else [False,True])]
            except (TimeoutError,RuntimeError,OSError) as e:
                log[str((name,n,roll))]=str(e)
                continue
            if not roll:
                ref=vals[0]['signatures']
            if (base,False) not in outcome and roll or any(v['signatures']!=ref for v in vals):
                log[str((name,n,roll))]='drift or missing baseline'
                continue
            outcome[n,roll]=[v['stats']['per'] for v in vals]
        log[name]={str(k):v for k,v in outcome.items()}
        if (base,False) in outcome:
            a=outcome[base,False]
            best=min(outcome,key=lambda k:(sum(outcome[k]),k[0]))
            if best[1] and (name=='standard' or sum(a)>=1.05*sum(outcome[best])):
                policy[name]=dict(n=best[0],rolling=True)
            policy[name].update(slower=max(outcome[policy[name]['n'],policy[name]['rolling']]),baseline=max(a))
    pilot=list((OUT/'raw').glob('speed-*/*.json.gz'))
    size=max([f.stat().st_size for f in pilot] or [1048576])
    estimate=size*30000+50*1024**3
    require(hw['free']>estimate,'disk projection')
    write(p,dict(max_raw=size,disk_projection=estimate,policy=policy,log=log,hw=hw,elapsed=ctl.elapsed()-end+2400))
    return policy
