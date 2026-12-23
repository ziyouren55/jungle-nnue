"""Run and pin correctness gates before timing J30-INT."""
import multiprocessing as mp
import platform
from pathlib import Path

from jungle_nnue.j30.benchmark import cores
from .base import HERE, KIT, LABELS, MODELS, OUT, REF, ROOT, build, dump, q16, read, require, seal, sha
from .verify import static_check, tasks, probe, oracle_data

GROUPS = [(label,n) for label in LABELS for n in ([8192,21194] if label.startswith('G1') else [21194])]


def plan():
    cpus=cores()[:12]
    require(len(cpus)==12,'require 12 separate cores')
    cpu=Path('/proc/cpuinfo').read_text().split('\n\n')[0]
    data=dict(build=build(),protocol=read(KIT/'protocol.json'),cpus=cpus,
              cpu=[line for line in cpu.splitlines() if line.startswith(('model name','flags'))],
              python=platform.python_version(),machine=platform.machine(),kernel=platform.release(),
              code={name:sha((HERE/name).read_bytes()) for name in ['native.py','verify.py','gate.py']},
              pins={},oracles={})
    for label in LABELS:
        doc=q16.extract(ROOT,REF,label)[0]
        data['pins'][label]=sha(q16.dump(doc))
        q16.verify(MODELS/label,doc)
    for label,cap in GROUPS:
        p=MODELS/f'{label}-{cap}-oracle.json'
        data['oracles'][p.name]=p.with_suffix('.sha256').read_text().strip()
        a=oracle_data(data,label,cap)
        require(a['reference']==q16.PIN and (a['label'],a['cap'])==(label,cap)
                and a['artifact_sha256']==data['pins'][label]
                and [r['index'] for r in a['rows']]==list(range(156)),p)
    seal(OUT/'build.json',data)
    return data


def cached(path,pin,compute=None):
    receipt=path.with_name(path.name+'.receipt')
    if receipt.exists():
        doc=read(receipt)
        require(doc['input']==pin and doc['output']==sha(path.read_bytes()),'receipt '+str(path))
    else:
        if compute is None:
            raise ValueError('incomplete '+str(path))
        # An interrupted write before the receipt is uncommitted. Recompute its whole group.
        from .base import atomic
        import gzip
        payload=dump(compute())
        atomic(path,gzip.compress(payload,compresslevel=3,mtime=0) if path.suffix=='.gz' else payload)
        seal(receipt,dict(input=pin,output=sha(path.read_bytes())))
    return read(path)


def gate(run=False):
    data=plan()
    base=sha(dump(data))
    results={}
    folder=OUT/'gate'
    for label in LABELS:
        def batch(name,fn):
            p=folder/(name+'.json.gz')
            v=cached(p,sha(dump([base,name])),fn if run else None)
            results[name]=sha(p.read_bytes())
            return v
        a=batch(label,lambda:static_check((data,label)))
        require(a['label']==label and a['counts']['start']==312,'walks')
        if run:
            print(label,'static',a['counts'],flush=True)
        for line,cap in GROUPS:
            if label!=line:
                continue
            def check():
                with mp.get_context('spawn').Pool(8) as pool:
                    return pool.map(probe,tasks(data,line,cap),chunksize=1)
            records=batch(f'{label}-{cap}',check)
            require(len(records)==32 and sum(len(d['interrupts']) for d in records)==18,'probe coverage')
            for d,t in zip(records,tasks(data,label,cap)):
                require((d['label'],d['cap'],d['variant'],d['mode'])==t[1:5]
                        and [r['index'] for r in d['rows']]==list(range(t[5],156,t[6])),'probe order')
            if run:
                print(label,cap,'search OK',flush=True)
    receipt=dict(build=base,checks=results)
    if run:
        seal(OUT/'gate.json',receipt)
    require(read(OUT/'gate.json')==receipt,'gate')
    return data,sha(dump(receipt))


if __name__=='__main__':
    gate(True)

