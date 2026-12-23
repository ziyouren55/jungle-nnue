"""Strict J30 integer artifacts and the isolated search/trace ABI."""
import ctypes as ct
from dataclasses import replace
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from jungle_nnue.engine import native_direct_den as den, native_history as hist
from jungle_nnue.engine.experimental_paths import open_search
from jungle_nnue.engine.native_search import NativeSearcher, CPosition
from jungle_nnue.engine.native_accumulator import NativeAccumulator
from jungle_nnue.engine.native_terra import Trace
from .base import MODELS, REF, ROOT, q16, require

ABI = 'j30-search-int16-int32-f64-v1'
ACC = 'j30-int16-int32-acc-v1'
COUNTS = ('pushes pops frames_ready full_views delta_views mirror_refreshes cost_refreshes '
          'full_rows delta_rows no_parent full_mode feature_extractions copy_bytes state_copy_bytes '
          'peak_frames restored feature_ns').split()
VIEW = 'full_views delta_views full_rows delta_rows full_mode no_parent mirror_refreshes cost_refreshes'.split()


class Stats(ct.Structure):
    _fields_ = [(k,ct.c_int64) for k in COUNTS] + [('by_view',(ct.c_int64*8)*2)]

    def data(self):
        result = {k:getattr(self,k) for k in COUNTS}
        result['by_view'] = [dict(zip(VIEW,v)) for v in self.by_view]
        return result


def validated(folder, label, pin):
    require(sys.byteorder=='little','little endian only')
    doc = json.loads(q16.checked(folder/'int-model.json',pin))
    src = REF['models']['models'][label]
    require(doc['label']==label and doc['schema']==q16.FMT and doc['source']==src
            and doc['shape']==[3684,512] and doc['layout']=='row-major'
            and doc['max_active']==256 and doc['limit']==32767 and doc['accumulator']=='int32'
            and doc['rounding']=='nearest-ties-even' and doc['scale']=='per-column power of two'
            and doc['bias']=='tail.f64le[0:512] after dequantization', 'integer layout')
    meta = doc['source_meta']
    require(meta['source_sha256']==src['source']['sha256'] and meta['endian']=='little'
            and meta['dtype']=='float64' and meta['relations.u32']==doc['files']['relations.u32']
            and set(doc['files'])==set(q16.FORMAT),'integer source')
    arrays = []
    for name,typ in [('front.i16le','<i2'),('scale.f64le','<f8'),
                     ('tail.f64le','<f8'),('relations.u32','<u4')]:
        entry=doc['files'][name]
        buf=q16.checked(folder/name,entry['sha256'])
        require(len(buf)==entry['size']==q16.FORMAT[name],name)
        arrays.append(np.frombuffer(buf,typ))
    return arrays


def bind(lib, entry):
    def fn(name,restype,*args):
        f=getattr(lib,name)
        f.argtypes=list(args)
        f.restype=restype
        return f
    v,i,s,c,t=ct.c_void_p,ct.c_int,ct.c_size_t,ct.c_char_p,ct.c_int64
    require(fn('jungle_search_abi',c)().decode()==ABI and
            fn('jungle_terra_acc_abi',c)().decode()==ACC,'incompatible integer library')
    require(fn('j30_backend',c)().decode()==entry['backend'] and
            fn('j30_diagnostic',i)()==int(entry['diagnostic']),'backend mismatch')
    require(fn('j30_trace_size',s)()==ct.sizeof(Trace) and
            fn('jungle_terra_acc_stats_size',s)()==ct.sizeof(Stats) and
            fn('jungle_search_history_stats_size',s)()==ct.sizeof(hist.HistoryStats) and
            fn('jungle_search_direct_den_stats_size',s)()==ct.sizeof(den.Stats),'layout mismatch')
    fn('j30_create',v,v,s,v,s,v,s,v,s,i,c,s)
    fn('j30_destroy',None,v)
    fn('jungle_terra_acc_create',v,v,v,i,i,t,t,t,t,i,c,s)
    fn('jungle_terra_acc_push',i,v,v,i,i,t,t,t,t,c,s)
    fn('jungle_terra_acc_pop',i,v,c,s)
    fn('jungle_terra_acc_stats',i,v,v,c,s)
    fn('jungle_terra_acc_destroy',None,v)
    fn('jungle_terra_acc_evaluate',i,v,v,v,c,s)
    for symbol in ('acc','history','direct_den'):
        fn('jungle_search_'+symbol+'_last_stats',i,v)
    if entry['diagnostic']:
        fn('j30_raw',i,v,v,s)


class Evaluator:
    handle=None

    def __init__(self, label, mode, pin, entry, folder=None):
        require(mode in ('FULL','DELTA'),'path')
        binary=ROOT/entry['path']
        q16.checked(binary,entry['sha256'])
        self.lib=ct.CDLL(str(binary))
        bind(self.lib,entry)
        arrays=validated(folder or MODELS/label,label,pin)
        err=ct.create_string_buffer(256)
        args=[item for a in arrays for item in (a.ctypes.data,a.size)]
        self.handle=self.lib.j30_create(*args,int(mode=='DELTA'),err,len(err))
        require(self.handle,err.value.decode())
        self.identity=dict(abi=ACC,artifact_sha256=pin,inference_path=mode,library_sha256=entry['sha256'],
                           backend=entry['backend'],diagnostic=entry['diagnostic'])

    def close(self):
        if self.handle:
            self.lib.j30_destroy(self.handle)
            self.handle=None

    def __del__(self):
        self.close()


class Stack(NativeAccumulator):
    def __init__(self, evaluator, position, capacity=401):
        self.lib=evaluator.lib
        self.evaluator=evaluator
        p=CPosition.from_position(position)
        err=ct.create_string_buffer(256)
        self.handle=self.lib.jungle_terra_acc_create(evaluator.handle,p.board,63,p.side,p.ply,p.nc,
                                                    p.mp,p.mn,capacity,err,len(err))
        require(self.handle,err.value.decode())
        self.positions=[position]

    def raw(self):
        buf=np.empty((2,512),dtype='<i4')
        require(self.handle and self.evaluator.handle and self.evaluator.identity['diagnostic']
                and not self.lib.j30_raw(self.handle,buf.ctypes.data,buf.size),'raw views unavailable')
        return buf

    def stats(self):
        out,err=Stats(),ct.create_string_buffer(256)
        require(self.handle and self.evaluator.handle and
                not self.lib.jungle_terra_acc_stats(self.handle,ct.byref(out),err,len(err)),err.value.decode())
        return out.data()


def check_counts(c,mode):
    require(c['restored']==1 and c['pushes']==c['pops'] and
            c['copy_bytes']==2048*c['delta_views'] and
            c['state_copy_bytes']==(c['pushes']+1)*ct.sizeof(CPosition) and
            c['full_views']+c['delta_views']==c['feature_extractions']==2*c['frames_ready'] and
            c['frames_ready']<=c['pushes']+1 and
            c['full_views']==sum(c[k] for k in VIEW[4:]) and
            all(c[k]==sum(v[k] for v in c['by_view']) for k in VIEW) and
            (c['full_mode']==0 if mode=='DELTA' else c['full_mode']==c['feature_extractions']),
            'invalid integer cache stats')


class IntegerResult(den.DenResult):
    def to_dict(self):
        return dict(super().to_dict(),algorithm='j30_int16_int32_f64',native_abi=ABI)


class Search(NativeSearcher):
    abi=ABI
    result_class=IntegerResult

    def search(self,position,**limits):
        r=super().search(position,**limits)
        acc,history,stats=Stats(),hist.HistoryStats(),den.Stats()
        require(not (self.lib.jungle_search_acc_last_stats(ct.byref(acc)) or
                     self.lib.jungle_search_history_last_stats(ct.byref(history)) or
                     self.lib.jungle_search_direct_den_last_stats(ct.byref(stats))), 'missing counters')
        c,h=acc.data(),history.to_dict()
        check_counts(c,self.identity['inference_path'])
        d=dict(enabled=stats.enabled,extra=stats.extra,totals=stats.totals.to_dict(),
               iterations=[s.to_dict() for s in stats.iterations[:r.completed_depth]])
        def fields(s):
            return dict(extension_triggers=s['triggers'],extension_nodes=s['nodes'],
                        extension_limit_leaves=s['limit_leaves'])
        r=replace(r,den_extension_plies=stats.extra,cache_stats=c,history_stats=h,den_stats=d,
                  iterations=tuple(dict(i,**fields(s)) for i,s in zip(r.iterations,d['iterations'])),
                  **fields(d['totals']))
        hist.validate_stats(h,r.to_dict(),True)
        den.validate_stats(d,r.to_dict(),True)
        return r


def make(label, mode, plan, variant='avx2-speed'):
    if mode=='B':
        return open_search(ROOT,REF['models'],label,path='B',probe=REF['probe'])
    pin=plan['pins'][label]
    if mode=='SIM':
        folder=MODELS/label
        doc=json.loads(q16.checked(folder/'int-model.json',pin))
        q16.verify(folder,doc)
        with TemporaryDirectory() as tmp:
            models=q16.simulated(folder,doc,Path(tmp))
            return open_search(ROOT,models,label,path='B',probe=REF['probe'])
    return Search(Evaluator(label,mode,pin,plan['build']['libs'][variant]))

