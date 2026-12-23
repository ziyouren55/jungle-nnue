"""Exercise the real stage scheduler on synthetic tasks, no engine processes involved."""
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
import os, sys, subprocess, tempfile
from jungle_nnue.j30_final import run as r
from jungle_nnue.j30_int.base import read, sha, seal, require

def execute(folder,stage,stop):
    r.OUT=Path(folder)
    r.STOP=r.OUT/'STOP'
    plan=dict(run_id='isolated-recovery-test')
    book=dict(queues={stage:[dict(family=str(i),keys=[],prefix=[]) for i in range(3)]})
    r.BATCH[stage]=4
    log=r.OUT/'calls'
    class Fake:
        def submit(self,fn,arg):
            job,path=arg
            f=Path(path)
            with log.open('a') as stream:
                stream.write(f"{job['family']} {job['seed']} {job['side']}\n")
            seal(f,dict(**job,run_id=plan['run_id'],turns=[],elapsed=0))
            if stop and len(log.read_text().splitlines())==6:
                os._exit(75)
            task=Future()
            task.set_result(dict(file=f.name,sha=sha(f.read_bytes()),bytes=f.stat().st_size,
                                 seconds=0,decisions=0))
            return task
    @contextmanager
    def pool(*args):
        yield Fake()
    r.pool=pool
    r.extraction=lambda raw,*args:[(x['family']+'-'+str(x['seed'])) for x in raw]
    r.replay=lambda x:None
    r.stage_run(plan,book,stage,stage,12)

if __name__=='__main__':
    if len(sys.argv)==3:
        execute(sys.argv[1],sys.argv[2],True)
    else:
        report={}
        for stage in ('fixed','pilot'):
            with tempfile.TemporaryDirectory(dir=os.environ["J30_FINAL_OUT"]) as tmp:
                child=subprocess.run([sys.executable,'-B',__file__,tmp,stage],stdout=subprocess.DEVNULL)
                require(child.returncode==75, 'stop')
                block=Path(tmp)/'stages'/stage/'block-0000.json.gz'
                before=block.stat().st_mtime_ns
                execute(tmp,stage,False)
                execute(tmp,stage,False)
                n=len((Path(tmp)/'calls').read_text().splitlines())
                xs=list(r.records(stage))
                require(before==block.stat().st_mtime_ns and n==(12 if stage=='fixed' else 8),'retry boundary')
                require(len({(x['family'],x['seed'],x['side']) for x in xs})==len(xs)==(12 if stage=='fixed' else 6),
                        'coverage')
                require([x['family'] for x in xs]==sorted(x['family'] for x in xs),'admission order')
                report[stage]=dict(abrupt_exit=child.returncode,calls=n,unique=len(xs),prior_unchanged=True,ordered=True)
        seal(Path(os.environ['J30_FINAL_OUT'])/'recovery.json',report)
        print(report)

