"""J31 private native attribution and output-equivalent FC block experiment."""
from study import *
from dispatch import n
import subprocess, shutil, tempfile
from collections import defaultdict
HERE=HOST/'host/G1-Mac'
BASE=HOST/'host/host-avx2/avx2-speed'
KEYS=['construction','search_other','moves','order','probe','store','make_unmake','destruction','mirror_changes',
      'relations','refresh','forward','reverse','copy','front','context','fc0','fc1','fc2','softmax','acc_other']
HEADER=r"""
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace diag31 {
using Clock=std::chrono::steady_clock;
inline thread_local int current=-1;
inline thread_local long long elapsed[21]={}, num[21]={};
inline thread_local Clock::time_point last;
inline void mark(int x) {
    const auto t=Clock::now();
    if(current>=0) elapsed[current]+=std::chrono::duration_cast<std::chrono::nanoseconds>(t-last).count();
    last=t;current=x;
    if(x>=0) ++num[x];
}
struct Guard {
    int prior;
    explicit Guard(int x):prior(current){mark(x);}
    ~Guard(){mark(prior);}
};
inline void report(long long copy,long long full,long long delta) {
    std::FILE* f=std::fopen(std::getenv("J31_TRACE"),"a");
    for(int i=0;i<21;++i) { std::fprintf(f,"%lld %lld ",elapsed[i],num[i]);elapsed[i]=num[i]=0; }
    std::fprintf(f,"%lld %lld %lld\n",copy,full,delta);std::fclose(f);
}
}
"""

def patch(root):
    src=root/'native'
    (src/'diag31.hpp').write_text(HEADER)
    def edit(f,*changes):
        v=f.read_text()
        for a,b in changes:
            require(a in v,(f.name,a))
            v=v.replace(a,b,1)
        f.write_text(v)
    def scope(x,k):
        return x,x+f' diag31::Guard _g{k}({k});'
    edit(src/'search_f64.cpp',('#include <algorithm>','#include "diag31.hpp"\n#include <algorithm>'),
         scope('std::vector<Move> moves(const Position& p) {',2),scope('Move hint{-1,-1};',3),
         ('++r.probes; auto it = table.find','diag31::Guard _tt(4); ++r.probes; auto it = table.find'),
         scope('void save(int depth, const Line& line, Bound bound) {',5),
         scope('Undo advance(Move m) {',6),scope('void restore(Move m, Undo u) {',6),
         scope('AccStep(void* c,const Position& p) : context(c) {',6),scope('~AccStep() {',6),
         ('validate(*p); Search search(model, *p, depth, nodes, limit, capacity, bool(ordering), bool(forced_loss), static_cast<Cancel*>(token), *out\n',
          'diag31::Guard _all(0); validate(*p); Search search(model, *p, depth, nodes, limit, capacity, bool(ordering), bool(forced_loss), static_cast<Cancel*>(token), *out\n'),
         ('search.run(); return 0;','diag31::mark(1); search.run(); diag31::mark(7); return 0;'))
    edit(src/'stack.inc',scope('void inspect_frame(size_t i) {',8),
         ('if(dst==src) {','if(dst==src) { diag31::Guard _refresh(10);'),
         ('x.raw=y.raw; counts.copy_bytes+=sizeof(x.raw);',
          '{diag31::Guard _cp(13); x.raw=y.raw; counts.copy_bytes+=sizeof(x.raw);} diag31::Guard _dir(kind==3?12:11);'))
    edit(src/'local.inc',scope('int& na) const {',9))
    edit(src/'terra_acc_f64.cpp',('#include "q16.hpp"','#include "diag31.hpp"\n#include "q16.hpp"'),
         scope('void evaluate(double* out,Trace* trace) {',20),
         ('const double* w=model.weights.data(); const double* bias=w;','diag31::mark(14); const double* w=model.weights.data(); const double* bias=w;'),
         ('context_block(input.data()+H,','diag31::mark(15); context_block(input.data()+H,'),
         *[(f'affine_layer(model,fc{i},',f'diag31::mark({16+i}); affine_layer(model,fc{i},') for i in range(3)],
         ('double maximum=*std::max_element','diag31::mark(19); double maximum=*std::max_element'))
    edit(root/'driver.cpp',('a.pushes==a.pops,"accumulator");','a.pushes==a.pops,"accumulator");\n    diag31::report(a.copy_bytes,a.full_rows,a.delta_rows);'))

def wider(src):
    # Eight independent AVX2 vectors rather than four, same operation order in each lane.
    f=src/'native/terra_simd_kernels.h'
    s=f.read_text()
    assert s.count('i+16<=rows;i+=16')==1
    s=s.replace('i+16<=rows;i+=16','i+32<=rows;i+=32').replace('sum[4]={};','sum[8]={};').replace('k<4;++k','k<8;++k')
    f.write_text(s)

def stages():
    out=defaultdict(list)
    data=[]
    for doc in j.records('LOCAL-1'):
        seed=doc['seed']
        for pl in (18,90,180):
            if len(doc['moves'])<=pl or len(out[seed,pl])>=16:continue
            p=initial_position()
            for xy in doc['moves'][:pl]:p=play(p,Move(*xy))
            line=' '.join(map(str,[p.ply,p.side,p.no_capture,*p.board]))
            out[seed,pl].append(line)
            data.append(dict(family=doc['family'],seed=seed,ply=pl,key=family(p)))
        if len(data)==96:break
    require(len(data)==96,'sample')
    return out,data

def experiment():
    require(n.verify(HERE)==read(HOST/'host/release.json')['release'] and
            sha(BASE.read_bytes())==read(HOST/'host/release.json')['avx2'],'version')
    os.sched_setaffinity(0,{PLAN['cpus'][0]})
    dest=W/'diag'
    if (dest/'summary.json').exists():return
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as work:
        src=Path(work)/'source'
        for k in ('driver.cpp','native'):
            if k=='native':shutil.copytree(HERE/k,src/k)
            else:
                src.mkdir()
                shutil.copyfile(HERE/k,src/k)
        patch(src)
        b=n.build(src,Path(work)/'b','avx2')
        anchor=read(HERE/'anchors.json')
        real,sample=stages()
        seal(dest/'sample.json',sample)
        cases=[]
        for s in SEEDS:
            lab='G1-'+str(s)
            cases.extend([(lab,k,real[s,k]) for k in (18,90,180)])
            cases.append((lab,0,anchor['roots']))
        raw=[]
        totals=Counter()
        traces=Counter()
        windows=defaultdict(Counter)
        path=Path(work)/'trace'
        os.environ['J31_TRACE']=str(path)
        for lab,stage,lines in cases:
            original=n.call(HERE,BASE,lab,'roots',lines)
            if not stage:require(original==read(HERE/'wsl-roots.json')[lab],'original search')
            for rep in range(2):
                result={}
                for label,binpath in ([('base',BASE),('timers',b)][::1 if rep==0 else -1]):
                    path.write_bytes(b'')
                    c=time.perf_counter()
                    got=n.call(HERE,binpath,lab,'roots',lines)
                    result[label]=time.perf_counter()-c
                    require(got==original,'profile search')
                    if label=='timers':
                        entries=path.read_text().splitlines()
                        require(len(entries)==len(lines),'profile rows')
                        for entry in entries:
                            v=list(map(int,entry.split()))
                            costs=Counter(dict(zip(KEYS,v[:42:2],strict=True)))
                            totals.update(costs)
                            windows[stage].update(costs)
                            traces.update(dict(zip(KEYS,v[1:42:2],strict=True)))
                            traces.update(dict(copy_bytes=v[42],full_rows=v[43],delta_rows=v[44]))
                raw.append(dict(model=lab,ply=stage,round=rep,**result))
        shares={k:v/sum(totals.values()) for k,v in totals.items()}
        fc=sum(shares[k] for k in ('fc0','fc1','fc2'))
        result=dict(timers_ns=totals,events=traces,shares=shares,by_ply_ns=windows,overhead=sum(x['timers'] for x in raw)/sum(x['base'] for x in raw)-1,
                   samples=raw,fc_share=fc,ideal_double_fc=1/(1-fc/2))
        print('Profile',shares,flush=True)
        if result['ideal_double_fc']>1.05:
            variant=Path(work)/'wider'
            shutil.copytree(HERE/'native',variant/'native')
            shutil.copyfile(HERE/'driver.cpp',variant/'driver.cpp')
            wider(variant)
            candidate=n.build(variant,Path(work)/'c','avx2')
            rows=[]
            for lab,stage,lines in cases:
                gold=n.call(HERE,BASE,lab,'roots',lines)
                require(n.call(HERE,candidate,lab,'roots',lines)==gold,'wider FC changed signature')
                for rep in range(4):
                    vals={}
                    for typ,binary in [('default',BASE),('wider',candidate)][::1 if rep%2==0 else -1]:
                        t=time.perf_counter()
                        got=n.call(HERE,binary,lab,'roots',lines)
                        vals[typ]=time.perf_counter()-t
                        require(got==gold,'variant mismatch')
                    rows.append(dict(model=lab,ply=stage,rep=rep,**vals))
            result.update(fc_test=rows,fc_ratio=sum(x['default'] for x in rows)/sum(x['wider'] for x in rows),
                          fc_sha=sha(candidate.read_bytes()))
        seal(dest/'summary.json',result)
        print('Diagnostic finished',result.get('fc_ratio'),flush=True)
if __name__=='__main__':experiment()

