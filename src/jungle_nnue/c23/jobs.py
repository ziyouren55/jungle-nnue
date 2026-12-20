"""Single-threaded H0 generation and sealed paired-game workers."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import gzip
import json
import multiprocessing as mp
import os
import time
from .. import playground_simd as native
from ..engine.rules import initial_position, Move, adjudicate
from ..engine.game import Game
from . import control as ctl
from .control import ROOT, OUT, CFG, read, sha, write, require
from .logic import digest, fingerprint, probability, replay, outcome


def native_spec():
    p=native.frozen_binding(ROOT,native.HASH,'H0')
    ref=p['models']['H0']
    require(ref['source']['sha256']==CFG['source_sha256'] and ref['artifact']['sha256']==
            '74f89082ceea7cf958a50638e3161c9e3e4944114490836f077d13f848d3a1e8','H0')
    return dict(library=p['library'],models={'H0':ref})


def engine(spec,key):
    ev=native.evaluator(ROOT,spec,key)
    e=native.make_searcher(ev,native.HASH)
    require(e.identity['simd_backend']=='avx2' and e.identity['library_sha256']==spec['library']['sha256'],'simd-v23')
    return e


def cores():
    used={}
    for i in sorted(os.sched_getaffinity(0)):
        path=ctl.Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list')
        used.setdefault(path.read_text().strip() if path.exists() else 'unknown',i)
    return list(used.values())[:10]


def init(spec,cpus,limit):
    global models,engines,deadline
    os.sched_setaffinity(0,{cpus[(mp.current_process()._identity[-1]-1)%len(cpus)]})
    models,engines,deadline=spec,{},limit


def search(key,p,n):
    if key not in engines:
        engines[key]=engine(models,key)
    r=engines[key].search(p,max_nodes=n,tt_capacity=50000)
    require(r.completed_depth and r.move==r.pv[0] and r.iterations[-1]['value']==r.value
            and r.iterations[-1]['move']==r.move.to_list() and r.to_dict()['root_restored'],'incomplete')
    kind=r.stop_reason if r.stop_reason.startswith('proven_') else 'exact'
    probability(r.value,kind)
    return dict(depth=r.completed_depth,move=r.move.to_list(),v=r.value,kind=kind,side=p.side,nodes=r.nodes,
                reason=r.stop_reason,evals=r.evaluations,pv=r.iterations[-1]['pv'],
                den=r.to_dict()['extension_triggers'],seconds=r.seconds)


def task(row,stage,nodes,freeze,seed=0,pair='H0-H0',side=1):
    x=dict(stage=stage,freeze=freeze,seed=seed,pair=pair,side=side,nodes=nodes,
           family=row['id'],prefix=row['moves'])
    x['key']=fingerprint(x)
    return x


def path(x):
    return OUT/'raw'/x['stage']/(x['key']+'.json.gz')


def get(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def compress(x):
    return gzip.compress(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode(),
                         compresslevel=2,mtime=0)


def validate(job,x):
    require(all(x[k]==v for k,v in job.items()) and x['moves'][:16]==x['prefix'],'binding')
    collect=job['stage'] in ('train','dev','pilot')
    g=replay(x,collect)
    if not collect:
        require(x['result']==outcome(x['end']['winner'],job['side']),'color')
    return g


def play(job):
    p=path(job)
    if p.exists():
        x=get(p)
        validate(job,x)
        return sha(p)
    if ctl.STOP.exists() or time.monotonic()>=deadline:
        return None
    g=Game(initial_position())
    for m in job['prefix']:
        g.push(Move(*m))
    left,right=job['pair'].split('-')
    names=[a if a=='H0' else a+'-'+str(job['seed']) for a in (left,right)]
    collect=job['stage'] in ('train','dev','pilot')
    turns=[]
    reject=False
    t0=time.monotonic()
    while not (end:=adjudicate(g.position)):
        p0=g.position
        r=search(names[int(p0.side!=job['side'])],p0,job['nodes'])
        turns.append(r)
        if collect and len(turns)==1 and abs(r['v'])>.85:
            reject=True
            break
        g.push(Move(*r['move']))
    x=dict(**job,moves=[m.to_list() for m in g.moves],end=end.to_dict() if end else None,
           result=outcome(end.winner,job['side']) if end else None,reject=reject,
           seconds=time.monotonic()-t0,turns=turns)
    validate(job,x)
    write(p,compress(x))
    return sha(p)


class Workers:
    def __init__(self,spec,player=play,limit=10):
        self.player=player
        self.spec=spec
        self.cpus=cores()[:limit]
        self.open()

    def open(self):
        self.executor=ProcessPoolExecutor(len(self.cpus),mp_context=mp.get_context('spawn'),
            initializer=init,initargs=(self.spec,self.cpus,time.monotonic()+CFG.get('no_new_games_after',41400)-ctl.elapsed()))

    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)

    def batch(self,jobs):
        pending=list(jobs)
        attempts={}
        while pending:
            ctl.check()
            fs={self.executor.submit(self.player,j):j for j in pending}
            pending=[]
            broken=False
            while fs:
                done,_=wait(fs,timeout=60,return_when=FIRST_COMPLETED)
                if not done:
                    print('waiting',len(fs),time.monotonic(),flush=True)
                for future in done:
                    job=fs.pop(future)
                    key=job['key']
                    try:
                        value=future.result()
                        if not value:
                            raise InterruptedError('STOP' if ctl.STOP.exists() else 'budget')
                        require(sha(path(job))==value,'write checksum')
                    except InterruptedError:
                        raise
                    except Exception as err:
                        if CFG.get('id')=='C26-v1' and isinstance(err,(ValueError,AssertionError)):
                            raise
                        attempts[key]=attempts.get(key,0)+1
                        ctl.s['failed_jobs'].append([key,str(err)[:160]])
                        ctl.tick()
                        if attempts[key]>2:
                            raise
                        ctl.s['retry_count']+=1
                        broken=True
                        pending.append(job)
            if broken:
                self.close()
                self.cpus=self.cpus[:max(1,len(self.cpus)//2)]
                self.open()
        return [sha(path(j)) for j in jobs]
