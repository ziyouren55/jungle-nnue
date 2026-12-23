"""Repeat failed timing probes after creating Misty stderr directory. No schedule changes."""
import runpy
runpy.run_path('scripts/j28.py')
from jungle_nnue.j28.dispatch import *


def probe(mode):
    book=jobs.get(OUT/'queues.gz')['queues']
    end=mark('speed',2400)
    started=ctl.elapsed()
    ctl.tick('复核 Misty 稳定字段，保留冻结策略')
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

    results={}
    ref=None
    for n,rolling in [(8,False),(8,True),(10,True),(12,True)]:
        try:
            vals=[trial('external',n,rolling,r) for r in [False,True]]
            if not rolling:
                ref=vals[0]['signatures']
            results[str((n,rolling))]=dict(secs=[v['stats']['per'] for v in vals],stable=all(v['signatures']==ref for v in vals))
            require(rolling or results[str((n,rolling))]['stable'],'baseline drift')
        except TimeoutError:
            break
    require(ref,'no baseline')
    write(OUT/'probe-recovery.json',dict(results=results,additional_seconds=ctl.elapsed()-started,
         reason='首次外部测速未建日志目录，已在原计时窗口补测。保留已冻结 8 路配置，仅作验证。'))
    ctl.tick('外部计时修复完成',OUT/'probe-recovery.json',status='PAUSED')


if __name__=='__main__':
    ctl.main(probe)
