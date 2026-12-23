"""Compact review archive. Recompute selection independently from extracted CSV."""
import csv
from collections import Counter,defaultdict
import io
import math
from pathlib import Path
import statistics as stats
import tempfile
import zipfile

import numpy as np

from .base import DATA, HERE, KIT, LABELS, MODELS, OUT, REF, ROOT, SRC, atomic, dump, read, require, sha
from .gate import GROUPS
from .post import check
from .speed import PATHS
from .verify import oracle_data


def table(rows):
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def aggregate(plan,docs,lock,extra):
    files={}
    roots=[]
    blocks=[]
    rounds=[]
    summaries=[]
    timing=defaultdict(list)
    env={}
    examples={}
    for d in docs:
        job=d['job']
        label,cap,width,rep=(job[k] for k in ('label','cap','width','rep'))
        name=job['key']
        for seq,r in enumerate(d['runs']):
            mode=r['mode']
            cols=dict(label=label,cap=cap,width=width,rep=rep,mode=mode,block=job['block'],sequence=seq+1)
            rows=[]
            peak=max(x['peak_kib'] for x in r['lanes'])
            for a in r['lanes']:
                for x in a['rows']:
                    j=x['index']
                    rows.append(x)
                    roots.append(dict(**cols,index=j,family=REF['roots'][j]['family'],cpu=a['cpu'],
                                      **{k:x[k] for k in ('seconds','nodes','evals','depth','stop','signature')},
                                      **{k:x['cache'].get(k,0) for k in
                                         ('full_views','delta_views','full_rows','delta_rows','copy_bytes',
                                          'no_parent','mirror_refreshes','cost_refreshes','state_copy_bytes')}))
                    if j==0 and rep==1:
                        examples[name+'-'+mode]=x['sample']
            blocks.append(dict(**cols,wall=r['wall'],roots=len(rows),nodes=sum(x['nodes'] for x in rows),
                               evaluations=sum(x['evals'] for x in rows),worker_peak_kib=peak))
            env[name+'-'+mode]=dict(before=r['before'],after=r['after'],lanes=[
                {k:v for k,v in a.items() if k!='rows'} for a in r['lanes']])
            timing[label,cap,width,mode,rep].append((r['wall'],rows,peak))
    speeds={}
    for (l,n,w,m,k),parts in sorted(timing.items()):
        wall=sum(a for a,_,_ in parts)
        rows=[x for _,batch,_ in parts for x in batch]
        require(len(parts)==6 and sorted(x['index'] for x in rows)==list(range(144)),'round')
        speeds[l,n,w,m,k]=144/wall
    for (l,n,w,m,k),parts in sorted(timing.items()):
        wall=sum(a for a,_,_ in parts)
        rows=[x for _,batch,_ in parts for x in batch]
        nodes=sum(x['nodes'] for x in rows)
        lat=np.percentile([x['seconds']*1000 for x in rows],[50,95,99])
        rounds.append(dict(label=l,cap=n,width=w,mode=m,rep=k,roots=len(rows),wall=wall,
                           roots_s=144/wall,ratio=speeds[l,n,w,m,k]/speeds[l,n,w,'B',k],
                           nodes=nodes,nps=nodes/wall,evaluations=sum(x['evals'] for x in rows),
                           depth=stats.mean(x['depth'] for x in rows),worker_peak_kib=max(x[2] for x in parts),
                           p50_ms=lat[0],p95_ms=lat[1],p99_ms=lat[2],
                           **{k:sum(x['cache'].get(k,0) for x in rows) for k in
                              ('full_views','delta_views','full_rows','delta_rows','copy_bytes','no_parent',
                               'mirror_refreshes','cost_refreshes','state_copy_bytes')}))
    for row in rounds:
        if row['rep']==1:
            cols={k:row[k] for k in ('label','cap','width','mode')}
            group=[r for r in rounds if all(r[k]==v for k,v in cols.items())]
            require(len(group)==3,'repeats')
            summaries.append(dict(**cols,**{k:stats.median(r[k] for r in group)
                                  for k in ('roots_s','ratio','nps','p50_ms','p95_ms','p99_ms','depth')}))
    oracles=[]
    coverage=[]
    static={}
    samples={}
    interrupts=[]
    for label,cap in GROUPS:
        oracle=oracle_data(plan,label,cap)
        a=oracle['all']
        oracles.append(dict(label=label,cap=cap,n=a['n'],
                            value_change=sum(x['fp_value']!=x['sim_value'] for x in oracle['rows']),
                            **{k:a[k] for k in ('move_diff','pv_diff','depth_diff','proven_diff')},
                            static_q_p95=a['static_q_abs']['p95'],search_q_max=a['search_q_abs']['maximum']))
        files[f'correctness/{label}-{cap}-oracle.json']=dump(oracle)
        ref=read(OUT/'gate'/f'{label}.json.gz')
        static[label]={k:v for k,v in ref.items() if k!='samples'}
        records=read(OUT/'gate'/f'{label}-{cap}.json.gz')
        counts=defaultdict(Counter)
        for item in records:
            mode=item['mode']
            variant=item['variant']
            key=f'{label}-{cap}-{variant}-{mode}'
            for c in item['interrupts']:
                interrupts.append(dict(task=key,**c))
            for x in item['rows']:
                j=x['index']
                if mode=='B':
                    require(x['signature']==REF['roots'][j]['signatures'][label][str(cap)],'B')
                else:
                    require(x['semantic']==oracle['rows'][j]['semantic_sha256'],'SIM')
                if j in [0,144] and mode in ['SIM','B','FULL'] and variant in ('original','avx2-speed'):
                    samples[key+'-'+str(j)]=x['sample']
                s=counts[variant,mode]
                s.update(dict(n=1,evals=x['evals'],nodes=x['nodes']))
                c=x['cache']
                for field in ('full_views','delta_views','no_parent','mirror_refreshes','cost_refreshes',
                              'full_rows','delta_rows','copy_bytes','feature_ns'):
                    s[field]+=c.get(field,0)
                for i,v in enumerate(c.get('by_view',[])):
                    for f,y in v.items():
                        s[f'v{i}_{f}']+=y
        for (v,m),s in counts.items():
            require(s['n']==156,'gate count')
            coverage.append(dict(label=label,cap=cap,variant=v,mode=m,**s))
    require(len(roots)==10368 and len(interrupts)==108 and len(coverage)==48,'counts')
    fields=sorted(set().union(*(r.keys() for r in coverage)))
    coverage=[{k:r.get(k,'') for k in fields} for r in coverage]
    for name,rows in [('speed/blocks',blocks),('speed/roots',roots),('speed/rounds',rounds),
                      ('speed/medians',summaries),('speed/cold',extra['cold']),('correctness/oracles',oracles),
                      ('correctness/probes',coverage),('correctness/cancellation',interrupts)]:
        files[name+'.csv']=table(rows)
    for name,obj in [('speed/environment',env),('speed/samples',examples),('correctness/examples',samples),
                     ('correctness/walk',static),('correctness/m4',extra['vectors']),
                     ('correctness/restart',extra['recovery']),('protocol/selection',lock)]:
        files[name+'.json']=dump(obj)
    result=dict(start=min(a['before']['epoch'] for a in env.values()),
                end=max(a['after']['epoch'] for a in env.values()),wall=sum(x['wall'] for x in blocks),
                views=sum(r['full_views']+r['delta_views'] for r in roots if r['mode']=='DELTA'),
                fallback=sum(r['no_parent'] for r in roots if r['mode']=='DELTA'),
                views_diag=sum(r['full_views']+r['delta_views'] for r in coverage
                               if r['mode']=='DELTA' and r['variant']=='avx2-check'),
                feature_ns=sum(r['feature_ns'] for r in coverage if r['mode']=='DELTA' and r['variant']=='avx2-check'),
                score=lock['score'],choice=lock['choice'],roots=len(roots),blocks=len(docs))
    files['speed/totals.json']=dump(result)
    return files

def signatures():
    rows=[]
    for label,cap in GROUPS:
        records=read(OUT/'gate'/f'{label}-{cap}.json.gz')
        by_index=[dict(label=label,cap=cap,index=j) for j in range(156)]
        for batch in records:
            v,m=batch['variant'],batch['mode']
            for x in batch['rows']:
                r=by_index[x['index']]
                if m=='B':
                    r.update(baseline=x['signature'],b_nodes=x['nodes'],b_evals=x['evals'])
                else:
                    r['sem_'+v+'_'+m]=x['semantic']
                    if m=='SIM':
                        r.update(sim_nodes=x['nodes'],sim_evals=x['evals'])
        rows.extend(by_index)
    return table(rows)


def package():
    from .memory import memory
    from .audit import audit
    data,docs,lock,extra=check()
    files=aggregate(data,docs,lock,extra)
    files['speed/memory.csv']=table(memory())
    files['correctness/signatures.csv']=signatures()
    files['00-RESULTS.md']=(ROOT/'docs/experiments/rl-j30-int/paths.md').read_bytes()
    require(sha(dump(lock)).encode() in files['00-RESULTS.md'],'wrong report for this selection')
    files['audit.py']=(HERE/'audit.py').read_bytes()
    for name in ('schedule.json','gate.json','build.json'):
        files['protocol/'+name]=(OUT/name).read_bytes()
    for label in LABELS:
        files['protocol/'+label+'-int-model.json']=(MODELS/label/'int-model.json').read_bytes()
        files['protocol/'+label+'-scale.f64le']=(MODELS/label/'scale.f64le').read_bytes()
    files['protocol/reference.json.gz']=(KIT/'tools/reference.json.gz').read_bytes()
    files['protocol/protocol.json']=(KIT/'protocol.json').read_bytes()
    py_files=['__init__','audit','base','gate','memory','native','post','report','speed','verify']
    for path in [*(HERE/(n+'.py') for n in py_files),SRC/'api.inc',SRC/'model.inc',SRC/'update.inc',
                 SRC/'overlay.patch',ROOT/'scripts/j30_int.sh']:
        files['source/'+str(path.relative_to(ROOT))]=path.read_bytes()
    for name in ['kernel/q16.hpp','kernel/selftest.cpp','tools/q16.py','tools/prepare.py']:
        files['source/kit/'+name]=(KIT/name).read_bytes()
    for p in [DATA/'selftest.log',OUT/'regression.log',OUT/'post.log',OUT/'timing.log',OUT/'gate.log']:
        files['correctness/'+p.name]=p.read_bytes().replace(str(ROOT).encode(),b'.')
    for name in ('selfplay','matches'):
        files[name+'/STATUS.md']='本次只核验历史根和推理路径。此阶段未启动，无新对局或数据。\n'.encode()
    files['SHA256SUMS']=''.join(f'{sha(raw)}  {name}\n' for name,raw in sorted(files.items())).encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for name,raw in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name,(2026,12,23,0,0,0)),raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        with zipfile.ZipFile(buf) as z:
            require(z.testzip() is None and set(z.namelist())==set(files),'zip integrity')
            z.extractall(tmp)
        result=audit(Path(tmp))
    for name,raw in files.items():
        if name.endswith('.csv') or name=='speed/totals.json':
            atomic(OUT/'tables'/name,raw)
    dest=OUT/'J30-INT-paths-review-20261223.zip'
    payload=buf.getvalue()
    if dest.exists():
        require(dest.read_bytes()==payload,'different review already exists')
    else:
        atomic(dest,payload)
    atomic(OUT/'review.json',dump(dict(file=dest.name,size=len(payload),sha256=sha(payload),verification=result)))
    print(dest,len(payload),sha(payload),result)


if __name__=='__main__':
    package()

