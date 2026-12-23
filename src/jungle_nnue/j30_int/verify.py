"""Activation, cancellation and fixed-node behavioral tests for the J30 integer paths."""
from collections import Counter
import json
import tempfile
from pathlib import Path
import time

import numpy as np

from jungle_nnue.engine.rules import Position, Move, initial_position, play, legal_moves
from jungle_nnue.j30.numerics import trajectories
from jungle_nnue.j30.benchmark import signature
from .base import ROOT, MODELS, OUT, REF, dump, q16, require, seal, sha
from .native import Evaluator, Stack, make

VARIANTS = ('scalar-check','avx2-check','avx2-speed')
MODES = ('FULL','DELTA')


def refused(fn):
    try:
        fn()
    except ValueError:
        return
    raise ValueError('invalid operation accepted')


def invalid_files(plan,label):
    lib=plan['build']['libs']['avx2-check']
    pin=plan['pins'][label]
    doc=json.loads(q16.checked(MODELS/label/'int-model.json',pin))
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        q16.export(ROOT,REF,label,dest/'other')
        dest=dest/'other'
        q16.verify(dest,doc)
        for name in ('int-model.json',*q16.FORMAT):
            f=dest/name
            data=f.read_bytes()
            for altered in (data[:-1],bytes([data[0]^1])+data[1:]):
                f.write_bytes(altered)
                refused(lambda: Evaluator(label,'FULL',pin,lib,dest))
            f.write_bytes(data)
        # Exercise layout checks even when a malformed document is independently rehashed.
        meta=dest/'int-model.json'
        for wrong in (dict(doc,schema='v0'),dict(doc,layout='column-major'),
                      dict(doc,source_meta=dict(doc['source_meta'],endian='big'))):
            meta.write_bytes(dump(wrong))
            refused(lambda: Evaluator(label,'FULL',sha(dump(wrong)),lib,dest))
        for f,raw in [('front.i16le',b'\x00\x80'),('scale.f64le',bytes(8)),
                      ('scale.f64le',np.float64(3.).tobytes()),('relations.u32',b'\x01\x00\x00\x00')]:
            target=dest/f
            orig=target.read_bytes()
            target.write_bytes(raw+orig[len(raw):])
            bad=dict(doc,files={**doc['files'],f:q16.info(target.read_bytes())})
            meta.write_bytes(dump(bad))
            refused(lambda: Evaluator(label,'FULL',sha(dump(bad)),lib,dest))
            target.write_bytes(orig)
        meta.write_bytes(dump(doc))
        refused(lambda: Evaluator('E-2522' if label!='E-2522' else 'G1-2521','FULL',pin,lib,dest))
        refused(lambda: Evaluator(label,'FULL',pin,dict(lib,backend='scalar')))
        refused(lambda: Evaluator(label,'FULL',pin,dict(lib,**{k:REF['probe'][k] for k in ('path','sha256')})))
    return dict(reexport=True,negative_cases=20)


def static_check(args):
    plan,label=args
    invalid=invalid_files(plan,label)
    sim=make(label,'SIM',plan)
    models={(v,m):make(label,m,plan,v) for v in VARIANTS[:2] for m in MODES}
    q,scales=q16.load_arrays(MODELS/label)
    bias=np.fromfile(MODELS/label/'tail.f64le',dtype='<f8',count=512)
    counts=Counter()
    work={v+'-'+m:Counter() for v,m in models}
    samples=[]
    for j,line in enumerate(trajectories(REF['roots'])):
        stacks={k:Stack(e.evaluator,line[0],len(line)) for k,e in models.items()}

        def check(pos,action):
            gold=sim.evaluator.trace(pos)
            raw=np.stack([q[ids].sum(0,dtype=np.int64) for ids in gold['views']])
            require(np.array_equal(np.clip(raw*scales+bias,0.,255./128),gold['front']), 'SIM front')
            for key,st in stacks.items():
                require(np.array_equal(st.raw(),raw),(label,j,action,key,'integer sum'))
                a=st.trace()
                require(a==gold,(label,j,action,key,[n for n in a if a[n]!=gold[n]]))
            counts[action]+=1
            if j<2 and pos.ply==line[3].ply:
                samples.append(dict(index=j//2,mirrored=bool(j%2),position=pos.to_dict(),
                                    sum_i32=raw.tolist(),trace=gold))

        check(line[0],'start')
        for a,p in zip(line,line[1:]):
            counts['captures']+=int(p.no_capture==0)
            changed=[i for i,(x,y) in enumerate(zip(a.board,p.board)) if x!=y]
            counts['jumps']+=int(abs(changed[0]-changed[1]) not in (1,7))
            for st in stacks.values():
                st.push(p)
            check(p,'pushed')
        for p in line[-2::-1]:
            for st in stacks.values():
                require(st.pop()==p,'parent')
            check(p,'undo')
        alt=next((play(line[0],m) for m in legal_moves(line[0]) if play(line[0],m)!=line[1]),None)
        if alt is not None:
            for st in stacks.values():
                st.push(alt)
            check(alt,'sibling')
            for st in stacks.values():
                st.pop()
            check(line[0],'sibling_undo')
        for (v,m),st in stacks.items():
            s=st.stats()
            require(s['restored'] and s['pushes']==s['pops'],'rollback')
            work[v+'-'+m].update({k:u for k,u in s.items() if k!='by_view'})
            st.close()
        if j%2==0:
            stacks={k:Stack(e.evaluator,line[0],len(line)) for k,e in models.items()}
            for st in stacks.values():
                for pos in line[1:]:
                    st.push(pos)
            check(line[-1],'lazy')
            for st in stacks.values():
                s=st.stats()
                require(s['frames_ready']==1 and s['full_views']==2,'lazy parent')
                for pos in line[-2::-1]:
                    require(st.pop()==pos,'undo')
                st.close()
    require(counts['jumps'] and counts['captures'] and counts['sibling'],'walk coverage')
    for k,s in work.items():
        if k.endswith('DELTA'):
            require(s['delta_views'] and s['delta_rows'] and s['mirror_refreshes'],(k,s))
        else:
            require(not s['delta_views'] and s['full_rows'],'FULL path')
    for e in models.values():
        root=initial_position()
        st=Stack(e.evaluator,root,2)
        refused(st.pop)
        refused(lambda:st.push(root))
        st.push(play(root,legal_moves(root)[0]))
        refused(lambda:st.push(root))
        st.pop()
        require(st.trace()==sim.evaluator.trace(root),'after failure')
        st.close()
        refused(st.raw)
        e.evaluator.close()
    sim.evaluator.close()
    return dict(label=label,invalid=invalid,counts=counts,work=work,samples=samples,
                scale_sha256=sha(scales.tobytes()),source=REF['models']['models'][label]['artifact'])


def cancellation(eng,pos,cap,expected):
    results=[]
    for reason,delay in [('cancelled',0),('cancelled',.01),('time_budget',.006)]:
        start=time.perf_counter()
        opt=dict(time_limit=delay) if reason=='time_budget' else dict(cancel=lambda:time.perf_counter()-start>=delay)
        d=eng.search(pos,**opt).to_dict()
        require(d['stop_reason']==reason and d['root_restored'] and d['cache_stats']['restored'],reason)
        require(not delay or d['nodes']>0,'no traversal')
        again=eng.search(pos,max_nodes=cap).to_dict()
        require(q16.semantic(again)==expected,'re-search differs from separate SIM process')
        results.append(dict(reason=reason,nodes=d['nodes'],depth=d['completed_depth'],restored=True))
    return results


def probe(args):
    plan,label,cap,variant,mode,offset,step=args
    engine=make(label,mode,plan,variant)
    oracle=oracle_data(plan,label,cap)
    checks=[]
    logs=[]
    for j in range(offset,156,step):
        row=REF['roots'][j]
        pos=Position.from_dict(row['pos'])
        expected=oracle['rows'][j]
        d=engine.search(pos,max_nodes=cap).to_dict()
        h=q16.semantic(d)
        tag=f'{label}-{cap}-{variant}-{mode}-{j}'
        if mode=='B':
            ok=signature(d)==row['signatures'][label][str(cap)]
        else:
            ok=h==expected['semantic_sha256']
        if not ok:
            seal(OUT/'failures'/(tag+'-'+str(time.time_ns())+'.json'),
                 dict(position=row,expected=expected,actual=d))
            raise ValueError('search differs '+tag)
        c=d['cache_stats']
        if mode in MODES and d['evaluations']:
            require(c['full_rows']+c['delta_rows']>0 and bool(c['feature_ns'])==(variant!='avx2-speed'),tag)
        if j==0 and mode in MODES:
            if variant.endswith('check'):
                st=Stack(engine.evaluator,pos)
                require([sha(a.tobytes()) for a in st.raw()]==[v['sum_i32le'] for v in expected['views']],tag)
                st.close()
            checks=cancellation(engine,pos,cap,expected['semantic_sha256'])
        logs.append(dict(index=j,semantic=h,signature=signature(d) if mode=='B' else None,
                         nodes=d['nodes'],evals=d['evaluations'],cache=c,
                         sample=d if j in (0,144) else None))
    engine.evaluator.close()
    return dict(label=label,cap=cap,variant=variant,mode=mode,interrupts=checks,rows=logs)


def oracle_data(plan,label,cap):
    name=f'{label}-{cap}-oracle.json'
    return json.loads(q16.checked(MODELS/name,plan['oracles'][name]))


def tasks(plan,label,cap):
    impl=[('original','B'),('original','SIM')]+[(v,m) for v in VARIANTS for m in MODES]
    # Strided slices balance sparse endgames with opening and midgame roots.
    return [(plan,label,cap,v,m,i,4) for i in range(4) for v,m in impl]

