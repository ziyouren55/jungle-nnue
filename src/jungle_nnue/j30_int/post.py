"""Independent cold loads, example vectors, and crash/restart tests for the integer trial."""
from itertools import groupby, permutations
import multiprocessing as mp
import os
from pathlib import Path
import resource
import signal
import tempfile
import time

from jungle_nnue.engine.rules import Position
from jungle_nnue.j30.benchmark import signature
from .base import LABELS, OUT, REF, dump, q16, read, require, seal, sha
from .gate import cached
from .native import make
from .speed import PATHS, schedule, run_speed, choose
from .verify import refused, oracle_data


def break_write(folder):
    import jungle_nnue.j30_int.base as base
    def incomplete(path,data):
        path.with_name(path.name+'.part').write_bytes(data[:10])
        os.kill(os.getpid(),signal.SIGKILL)
    base.atomic=incomplete
    cached(folder/'two.json.gz','key-2',lambda:dict(block=2,paths=PATHS))


def recovery():
    jobs=schedule()
    require(len(set(j['key'] for j in jobs))==144,'job ids')
    for _,group in groupby(jobs,lambda x:(x['label'],x['width'],x['rep'])):
        part=list(group)
        require(sorted(i for j in part for i in j['indices'])==list(range(144)),'indices')
        require(sorted(tuple(j['order']) for j in part)==sorted(permutations(PATHS)),'orders')
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder=Path(tmp)
        first=folder/'one.json.gz'
        second=folder/'two.json.gz'
        cached(first,'key-1',lambda:dict(block=1))
        old=first.stat().st_mtime_ns
        proc=mp.get_context('spawn').Process(target=break_write,args=(folder,))
        proc.start()
        proc.join(30)
        require(proc.exitcode==-signal.SIGKILL and not second.exists()
                and (folder/'two.json.gz.part').stat().st_size==10,'kill')
        refused(lambda:cached(second,'key-2'))
        calls=[]
        def retry():
            calls.append(2)
            return dict(block=2,paths=list(PATHS))
        a=cached(first,'key-1',retry)
        b=cached(second,'key-2',retry)
        require(first.stat().st_mtime_ns==old and a['block']==1 and b['paths']==list(PATHS)
                and b==cached(second,'key-2',retry) and calls==[2],'restart')
        refused(lambda:cached(second,'wrong'))
        second.write_bytes(second.read_bytes()[:-1])
        refused(lambda:cached(second,'key-2',retry))
    return dict(fixture='synthetic receipts, same storage code',signal=proc.exitcode,
                resumed=calls,kept=[1],mismatched_key_refused=True,damage_refused=True,unique_jobs=len(jobs))


def cold(task):
    data,label,m,cap=task
    os.sched_setaffinity(0,{data['cpus'][0]})
    pos=Position.from_dict(REF['roots'][0]['pos'])
    start=time.perf_counter()
    e=make(label,m,data)
    loaded=time.perf_counter()
    d=e.search(pos,max_nodes=cap).to_dict()
    end=time.perf_counter()
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    e.evaluator.close()
    if m=='B':
        require(signature(d)==REF['roots'][0]['signatures'][label][str(cap)],'cold B')
    else:
        require(q16.semantic(d)==oracle_data(data,label,cap)['rows'][0]['semantic_sha256'],'cold int')
    return dict(label=label,mode=m,cap=cap,load_s=loaded-start,first_s=end-loaded,peak_kib=peak)


def extra(data,lock):
    smoke=recovery()
    tasks=[(data,l,m,8192 if l.startswith('G1') else 21194) for l in LABELS for m in PATHS]
    with mp.get_context('spawn').Pool(1,maxtasksperchild=1) as pool:
        memory=pool.map(cold,tasks,chunksize=1)
    vectors={}
    for label in LABELS:
        cap=8192 if label.startswith('G1') else 21194
        a=read(OUT/'gate'/(label+'.json.gz'))
        sim=make(label,'SIM',data)
        eng=make(label,lock['choice'],data)
        for sample in a['samples']:
            pos=Position.from_dict(sample['position'])
            d=eng.search(pos,max_nodes=cap).to_dict()
            h=q16.semantic(d)
            require(h==q16.semantic(sim.search(pos,max_nodes=cap).to_dict()),'vector search')
            if not sample['mirrored']:
                require(h==oracle_data(data,label,cap)['rows'][0]['semantic_sha256'],'example')
            sample.update(semantic_sha256=h,cap=cap,move=d['move'],pv=d['pv'],nodes=d['nodes'])
        vectors[label]={k:a[k] for k in ('samples','scale_sha256','source')}
        vectors[label]['int_manifest_sha256']=data['pins'][label]
        eng.evaluator.close()
        sim.evaluator.close()
    return dict(recovery=smoke,cold=memory,vectors=vectors)


def check(run=False):
    plan,docs,lock=run_speed()
    require(choose(docs)['choice']==lock['choice'],'selection')
    task=sha(dump([sha(Path(__file__).read_bytes()),lock]))
    more=cached(OUT/'extra.json.gz',task,(lambda:extra(plan,lock)) if run else None)
    require(len(more['cold'])==12 and len(more['vectors'])==4,'extra checks')
    return plan,docs,lock,more


if __name__=='__main__':
    check(True)
    print('PASS | signatures, block coverage, recovery, cold loads and M4 examples')

