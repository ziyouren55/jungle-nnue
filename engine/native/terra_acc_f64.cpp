// Add a resident exactness mask and lazy frames; keep the original full kernel.
#define jungle_terra_create jungle_terra_base_create
#define jungle_terra_destroy jungle_terra_base_destroy
#include "terra_f64.cpp"
#undef jungle_terra_create
#undef jungle_terra_destroy
#include "terra_acc_f64.h"
#include <cstring>
#include <limits>

namespace {
struct AccModel : Model {
    std::array<bool,H> safe{};
    std::vector<int> safe_columns, unsafe_columns;
    std::vector<std::pair<int,int>> safe_spans;
    AccModel(const double* w,size_t nw,const uint32_t* table,size_t nt) : Model(w,nw,table,nt) {
        for(int j=0;j<H;++j) {
            int unit=9999, maximum=-9999;
            for(int id=0;id<N;++id) {
                double value=weights[id*H+j]; if(value==0.) continue;
                uint64_t bits; std::memcpy(&bits,&value,sizeof(bits)); bits&=(uint64_t(1)<<63)-1;
                int exponent=int(bits>>52); uint64_t mantissa=bits&((uint64_t(1)<<52)-1);
                int scale=-1074;
                if(exponent) { mantissa|=uint64_t(1)<<52; scale=exponent-1023-52; }
                int low=scale+__builtin_ctzll(mantissa), high=scale+63-__builtin_clzll(mantissa);
                unit=std::min(unit,low); maximum=std::max(maximum,high);
            }
            // Any subset of at most 256 rows fits in 53 integer bits, without overflow.
            // Removing old IDs first and adding new IDs preserves this subset invariant.
            safe[j]=maximum<=1015 && maximum-unit<=44;
            (safe[j] ? safe_columns : unsafe_columns).push_back(j);
        }
        for(int begin=0;begin<H;) {
            if(!safe[begin]) { ++begin; continue; }
            int end=begin+1; while(end<H && safe[end]) ++end;
            safe_spans.emplace_back(begin,end); begin=end;
        }
    }
};
struct AccState {
    std::array<int,S> board; int side; int64_t ply,nc,mp,mn;
    bool operator==(const AccState& b) const { return board==b.board && side==b.side && ply==b.ply && nc==b.nc && mp==b.mp && mn==b.mn; }
};
AccState state(const int* board,int n,int side,int64_t ply,int64_t nc,int64_t mp,int64_t mn) {
    validate(board,n,side,ply,nc,mp,mn); AccState p{}; std::copy(board,board+S,p.board.begin());
    p.side=side; p.ply=ply; p.nc=nc; p.mp=mp; p.mn=mn; return p;
}
struct AccView {
    std::vector<int> ids; std::array<double,H> raw; bool mirrored;
};
struct AccFrame {
    AccState position; std::array<AccView,2> views; bool ready;
    explicit AccFrame(const AccState& p) : position(p), ready(false) {}
};
class Accumulator {
    const AccModel& model; AccState original; size_t capacity;
    std::vector<AccFrame> frames; JungleAccStats counts{};
    void full(AccView& view) {
        view.raw.fill(0.);
        for(int id:view.ids) {
#ifdef JUNGLE_SIMD
            jungle_row_add(view.raw.data(),model.weights.data()+id*H,H,false,model.simd_enabled);
#else
            for(int j=0;j<H;++j) view.raw[j]+=model.weights[id*H+j];
#endif
        }
        ++counts.full_views; counts.full_rows+=int64_t(view.ids.size());
    }
    void ensure(size_t depth) {
        if(frames[depth].ready) return;
        if(depth) ensure(depth-1);
        auto& frame=frames[depth];
        std::array<std::array<int,S>,2> boards{frame.position.board,opposite(frame.position.board)};
        for(int v=0;v<2;++v) {
            auto& out=frame.views[v]; out.ids=features(model,boards[v],out.mirrored); ++counts.feature_extractions;
            if(!depth) { full(out); continue; }
            const auto& parent=frames[depth-1].views[v];
            if(out.mirrored!=parent.mirrored) { ++counts.mirror_refreshes; full(out); continue; }
            std::array<int,ACTIVE> removed{},added{}; int nr=0,na=0;
            size_t a=0,b=0;
            while(a<parent.ids.size() || b<out.ids.size()) {
                if(b==out.ids.size() || (a<parent.ids.size() && parent.ids[a]<out.ids[b])) removed[nr++]=parent.ids[a++];
                else if(a==parent.ids.size() || out.ids[b]<parent.ids[a]) added[na++]=out.ids[b++];
                else { ++a; ++b; }
            }
            if(size_t(nr+na)>=out.ids.size()) { ++counts.fallback_refreshes; full(out); continue; }
            std::copy(parent.raw.begin(),parent.raw.end(),out.raw.begin()); counts.copy_bytes+=sizeof(out.raw);
            for(int i=0;i<nr;++i) {
                const double* row=model.weights.data()+removed[i]*H;
                for(auto span:model.safe_spans) {
#ifdef JUNGLE_SIMD
                    jungle_row_add(out.raw.data()+span.first,row+span.first,span.second-span.first,true,model.simd_enabled);
#else
                    for(int j=span.first;j<span.second;++j) out.raw[j]-=row[j];
#endif
                }
            }
            for(int i=0;i<na;++i) {
                const double* row=model.weights.data()+added[i]*H;
                for(auto span:model.safe_spans) {
#ifdef JUNGLE_SIMD
                    jungle_row_add(out.raw.data()+span.first,row+span.first,span.second-span.first,false,model.simd_enabled);
#else
                    for(int j=span.first;j<span.second;++j) out.raw[j]+=row[j];
#endif
                }
            }
            for(int j:model.unsafe_columns) out.raw[j]=0.;
            for(int id:out.ids) for(int j:model.unsafe_columns) out.raw[j]+=model.weights[id*H+j];
            ++counts.delta_views; counts.delta_rows+=nr+na;
            if(!model.unsafe_columns.empty()) counts.unsafe_rows+=int64_t(out.ids.size());
        }
        frame.ready=true; ++counts.frames_ready;
    }
public:
    Accumulator(const AccModel& m,const AccState& p,size_t cap) : model(m), original(p), capacity(cap) {
        frames.reserve(cap); frames.emplace_back(p); counts.peak_frames=1;
        counts.safe_columns=int64_t(m.safe_columns.size()); counts.unsafe_columns=int64_t(m.unsafe_columns.size());
        counts.state_copy_bytes=sizeof(AccState);
    }
    void push(const AccState& p) {
        const auto& old=frames.back().position;
        if(frames.size()>=capacity) throw std::runtime_error("accumulator frame capacity");
        if(old.ply==std::numeric_limits<int64_t>::max() || p.ply!=old.ply+1 || p.side!=-old.side || p.mp!=old.mp || p.mn!=old.mn)
            throw std::runtime_error("accumulator turn or rules differ");
        frames.emplace_back(p); ++counts.pushes; counts.state_copy_bytes+=sizeof(AccState);
        counts.peak_frames=std::max(counts.peak_frames,int64_t(frames.size()));
    }
    void pop() {
        if(frames.size()<2) throw std::runtime_error("cannot pop accumulator root");
        frames.pop_back(); ++counts.pops;
    }
    JungleAccStats stats() const {
        auto out=counts; out.restored=frames.size()==1 && frames.front().position==original; return out;
    }
    void evaluate(double* out,Trace* trace) {
        ensure(frames.size()-1); const auto& frame=frames.back(); const auto& p=frame.position;
        const double* w=model.weights.data(); const double* bias=w+N*H;
        std::array<double,H+17> input{}; std::array<double,32> first{},second{};
        std::array<double,64> h0{},h1{}; std::array<double,128> tail{}; std::array<double,3> logits{};
        for(int view=0;view<2;++view) {
            int fixed_view=p.side==1 ? view : 1-view; const auto& cache=frame.views[fixed_view];
            std::array<double,H> front{};
            #if defined(JUNGLE_HAS_X86_SIMD) && defined(JUNGLE_SIMD_FRONT)
            if(model.simd_enabled) {
                jungle_simd_front<H>(cache.raw.data(),bias,FRONT,front.data(),input.data()+view*(H/2));
            } else
            #endif
            {
                for(int j=0;j<H;++j) front[j]=std::clamp(cache.raw[j]+bias[j],0.,FRONT);
                for(int j=0;j<H/2;++j) input[view*(H/2)+j]=front[j]*front[H/2+j]/4.;
            }
            if(trace) {
                trace->count[view]=int(cache.ids.size()); trace->mirrored[view]=cache.mirrored;
                std::copy(cache.ids.begin(),cache.ids.end(),trace->ids[view]); std::copy(front.begin(),front.end(),trace->front[view]);
            }
        }
        context_block(input.data()+H,p.mp,p.ply); context_block(input.data()+H+7,p.mn,p.nc);
        const double* fc0=bias+H; const double* b0=fc0+32*(H+17); const double* fc1=b0+32;
        const double* b1=fc1+32*64; const double* fc2=b1+32; const double* b2=fc2+3*128;
        affine_layer(model,fc0,b0,input.data(),32,H+17,first.data()); activate(first.data(),h0.data(),2.);
        affine_layer(model,fc1,b1,h0.data(),32,64,second.data()); activate(second.data(),h1.data(),1.);
        std::copy(h0.begin(),h0.end(),tail.begin()); std::copy(h1.begin(),h1.end(),tail.begin()+64);
        affine_layer(model,fc2,b2,tail.data(),3,128,logits.data()); double skip=first[30]-first[31]; logits[0]+=skip; logits[1]-=skip;
        double maximum=*std::max_element(logits.begin(),logits.end()),total=0.;
        for(int i=0;i<3;++i) { if(!std::isfinite(logits[i])) throw std::runtime_error("nonfinite accumulator inference"); out[i]=std::exp(logits[i]-maximum); total+=out[i]; }
        for(int i=0;i<3;++i) out[i]/=total;
        if(trace) {
            std::copy(input.begin(),input.begin()+H,trace->product); std::copy(input.begin()+H,input.end(),trace->context);
            std::copy(first.begin(),first.end(),trace->first); std::copy(h0.begin(),h0.end(),trace->h0);
            std::copy(h1.begin(),h1.end(),trace->h1); std::copy(logits.begin(),logits.end(),trace->logits);
            std::copy(out,out+3,trace->probabilities);
        }
    }
};
}
extern "C" {
const char* jungle_terra_acc_abi() { return "jungle-terra-acc-exact-f64-v1"; }
size_t jungle_terra_acc_stats_size() { return sizeof(JungleAccStats); }
void* jungle_terra_create(const double* weights,size_t nw,const uint32_t* table,size_t nt,char* err,size_t ne) {
    try { return static_cast<Model*>(new AccModel(weights,nw,table,nt)); }
    catch(const std::exception& e) { error(err,ne,e.what()); return nullptr; }
}
void jungle_terra_destroy(void* model) { delete static_cast<AccModel*>(static_cast<Model*>(model)); }
int jungle_terra_acc_columns(void* model,uint8_t* out,char* err,size_t ne) {
    try {
        if(!model || !out) throw std::runtime_error("invalid accumulator model");
        const auto& m=*static_cast<AccModel*>(static_cast<Model*>(model));
        for(int j=0;j<H;++j) out[j]=m.safe[j];
        return 0;
    } catch(const std::exception& e) { error(err,ne,e.what()); return 1; }
}
void* jungle_terra_acc_create(void* model,const int* board,int n,int side,int64_t ply,int64_t nc,int64_t mp,int64_t mn,int capacity,char* err,size_t ne) {
    try {
        if(!model || capacity<1 || capacity>401) throw std::runtime_error("invalid accumulator request");
        return new Accumulator(*static_cast<AccModel*>(static_cast<Model*>(model)),state(board,n,side,ply,nc,mp,mn),size_t(capacity));
    } catch(const std::exception& e) { error(err,ne,e.what()); return nullptr; }
}
void jungle_terra_acc_destroy(void* context) { delete static_cast<Accumulator*>(context); }
int jungle_terra_acc_push(void* context,const int* board,int n,int side,int64_t ply,int64_t nc,int64_t mp,int64_t mn,char* err,size_t ne) {
    try {
        if(!context) throw std::runtime_error("null accumulator");
        static_cast<Accumulator*>(context)->push(state(board,n,side,ply,nc,mp,mn)); return 0;
    } catch(const std::exception& e) { error(err,ne,e.what()); return 1; }
}
int jungle_terra_acc_pop(void* context,char* err,size_t ne) {
    try {
        if(!context) throw std::runtime_error("null accumulator");
        static_cast<Accumulator*>(context)->pop(); return 0;
    } catch(const std::exception& e) { error(err,ne,e.what()); return 1; }
}
int jungle_terra_acc_evaluate(void* context,double* out,void* trace,char* err,size_t ne) {
    try {
        if(!context || !out) throw std::runtime_error("null accumulator output");
        static_cast<Accumulator*>(context)->evaluate(out,static_cast<Trace*>(trace)); return 0;
    } catch(const std::exception& e) { error(err,ne,e.what()); return 1; }
}
int jungle_terra_acc_stats(void* context,JungleAccStats* out,char* err,size_t ne) {
    try {
        if(!context || !out) throw std::runtime_error("null accumulator statistics");
        *out=static_cast<Accumulator*>(context)->stats(); return 0;
    } catch(const std::exception& e) { error(err,ne,e.what()); return 1; }
}
}
