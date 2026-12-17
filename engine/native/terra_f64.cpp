// Full terrain-v3 evaluation. C ABI, scalar Float64, no training dependencies.
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef JUNGLE_SIMD
#include "terra_simd_kernels.h"
#endif
#ifdef JUNGLE_PRECISION
#include "terra_precision.h"
#endif

namespace {
constexpr int H = 512, N = 3684, S = 63, ACTIVE = 256;
constexpr size_t TABLE_SIZE = 17 * S * S * 17;
constexpr size_t WEIGHTS = N * H + H + 32 * (H + 17) + 32 + 32 * 64 + 32 + 3 * 128 + 3;
constexpr double FRONT = 255. / 128., CLIP = 127. / 128.;
int index(int pc) { return pc < 0 ? 17 + pc : pc; }
bool water(int sq) { int x=sq%7, y=sq/7; return y>=3 && y<=5 && (x==1 || x==2 || x==4 || x==5); }
int den(int pc) { return pc>0 ? 59 : 3; }
struct Edge { int target; uint64_t blockers; std::array<uint32_t,17> ids; };
struct Model {
    std::vector<double> weights;
#ifdef JUNGLE_PRECISION
    std::vector<JunglePrecisionLayer> precision;
#endif
#ifdef JUNGLE_SIMD
    bool simd_enabled=jungle_simd_available();
    std::vector<double> packed0,packed1,packed2;
#endif
    std::array<std::vector<Edge>,17*S> edges;
    Model(const double* w, size_t nw, const uint32_t* table, size_t nt) {
        if (!w || !table || nw!=WEIGHTS || nt!=TABLE_SIZE) throw std::runtime_error("buffer shape differs");
        weights.assign(w,w+nw);
#ifdef JUNGLE_PRECISION
        // Reject nonfinite source values before any floating-to-integer conversion.
        for(double value:weights) if(!std::isfinite(value)) throw std::runtime_error("nonfinite weight");
#endif
#ifdef JUNGLE_SIMD
        auto pack=[](const double* src,int rows,int cols,std::vector<double>& dst) {
            dst.resize(rows*cols);
            for(int j=0;j<cols;++j) for(int i=0;i<rows;++i) dst[j*rows+i]=src[i*cols+j];
        };
        const double* fc0=w+N*H+H; const double* fc1=fc0+32*(H+17)+32;
        const double* fc2=fc1+32*64+32;
        pack(fc0,32,H+17,packed0); pack(fc1,32,64,packed1); pack(fc2,3,128,packed2);
#ifdef JUNGLE_PRECISION
        precision.emplace_back(fc0,fc0+32*(H+17),32,H+17);
        precision.emplace_back(fc1,fc1+32*64,32,64);
        precision.emplace_back(fc2,fc2+3*128,3,128);
#endif
#endif
        for (double v:weights) if (!std::isfinite(v)) throw std::runtime_error("nonfinite weight");
        for(int pc=0;pc<17;++pc) for(int src=0;src<S;++src) for(int dst=0;dst<S;++dst) {
            Edge edge{dst,0,{}}; bool present=false;
            for(int victim=0;victim<17;++victim) {
                uint32_t id=table[((pc*S+src)*S+dst)*17+victim];
                if (id && (id<1008 || id>=N || pc==0 || victim==0)) throw std::runtime_error("invalid relation ID");
                edge.ids[victim]=id; present|=id!=0;
            }
            if (!present) continue;
            if (src==dst || (src%7!=dst%7 && src/7!=dst/7)) throw std::runtime_error("invalid relation geometry");
            int step=src/7==dst/7 ? 1 : 7;
            for(int sq=std::min(src,dst)+step;sq<std::max(src,dst);sq+=step) edge.blockers|=uint64_t(1)<<sq;
            edges[pc*S+src].push_back(edge);
        }
    }
};
struct Trace {
    int count[2], ids[2][ACTIVE], mirrored[2];
    double context[17], front[2][H], product[H], first[32], h0[64], h1[64], logits[3], probabilities[3];
};
void error(char* out,size_t size,const char* message) { if(out && size) std::snprintf(out,size,"%s",message); }
void validate(const int* board,int n,int side,int64_t ply,int64_t no_capture,int64_t max_ply,int64_t max_nc) {
    if(!board || n!=S || (side!=1 && side!=-1) || ply<0 || no_capture<0 || no_capture>ply || max_ply<0 || max_nc<0)
        throw std::runtime_error("invalid state header");
    std::array<bool,17> seen{};
    for(int sq=0;sq<S;++sq) {
        int pc=board[sq];
        if(pc < -8 || pc > 8) throw std::runtime_error("invalid piece");
        if(!pc) continue;
        if(seen[index(pc)] || (water(sq) && std::abs(pc)!=1) || sq==den(pc))
            throw std::runtime_error("invalid board inventory or terrain");
        seen[index(pc)]=true;
    }
    if(board[59]<0 && board[3]>0) throw std::runtime_error("both dens invaded");
}
std::array<int,S> opposite(const std::array<int,S>& board) {
    std::array<int,S> out{};
    for(int sq=0;sq<S;++sq) out[sq]=-board[(8-sq/7)*7+sq%7];
    return out;
}
bool canonical(std::array<int,S>& board) {
    // piece_list order is side, rank, square. Inventory has one of each kind.
    bool flip=false;
    for(int side: {1,-1}) {
        bool decided=false;
        for(int rank=1;rank<=8 && !decided;++rank) for(int sq=0;sq<S;++sq) if(board[sq]==side*rank) {
            int reflected=sq/7*7+6-sq%7;
            if(reflected!=sq) { flip=reflected<sq; decided=true; }
            break;
        }
        if(decided) break;
    }
    if(flip) for(int y=0;y<9;++y) for(int x=0;x<3;++x) std::swap(board[y*7+x],board[y*7+6-x]);
    return flip;
}
std::vector<int> features(const Model& m,std::array<int,S> board,bool& mirrored) {
    mirrored=canonical(board); uint64_t occupied=0;
    for(int sq=0;sq<S;++sq) if(board[sq]) occupied|=uint64_t(1)<<sq;
    std::vector<int> ids; ids.reserve(ACTIVE);
    for(int sq=0;sq<S;++sq) if(int pc=board[sq]) {
        ids.push_back(((pc>0?0:8)+std::abs(pc)-1)*S+sq);
        for(const auto& edge:m.edges[index(pc)*S+sq]) {
            uint32_t id=edge.ids[index(board[edge.target])];
            if(id && !(occupied&edge.blockers)) ids.push_back(id);
        }
    }
    std::sort(ids.begin(),ids.end());
    if(ids.size()>ACTIVE || std::adjacent_find(ids.begin(),ids.end())!=ids.end()) throw std::runtime_error("feature collision");
    return ids;
}
void context_block(double* out,int64_t limit,int64_t count) {
    if(!limit) { std::fill(out,out+7,0.); return; }
    int64_t remaining=count>=limit ? 0 : limit-count;
    out[0]=1.; const double scales[]={150.,50.,15.,5.,1.5};
    for(int i=0;i<5;++i) out[i+1]=double(float(std::exp(-double(remaining)/scales[i])));
    out[6]=double(2*(remaining%2)-1);
}
void affine(const double* w,const double* bias,const double* x,int rows,int cols,double* out) {
    for(int i=0;i<rows;++i) { double sum=0.; for(int j=0;j<cols;++j) sum+=w[i*cols+j]*x[j]; out[i]=sum+bias[i]; }
}
void affine_layer(const Model& m,const double* w,const double* bias,const double* x,int rows,int cols,double* out) {
#ifdef JUNGLE_PRECISION
    (void)w;(void)bias;(void)rows;
    m.precision[cols==H+17?0:(cols==64?1:2)].evaluate(x,out,m.simd_enabled);return;
#endif
#if defined(JUNGLE_SIMD) && defined(JUNGLE_HAS_X86_SIMD)
    if(m.simd_enabled) {
        const double* packed=cols==H+17?m.packed0.data():(cols==64?m.packed1.data():m.packed2.data());
        jungle_simd_affine(packed,bias,x,rows,cols,out); return;
    }
#endif
    (void)m; affine(w,bias,x,rows,cols,out);
}
void activate(const double* x,double* out,double scale) {
    for(int i=0;i<32;++i) { double a=x[i]/scale; out[i]=std::min(a*a,CLIP); out[32+i]=std::clamp(a,0.,CLIP); }
}
void evaluate(const Model& m,const int* board,int side,int64_t ply,int64_t nc,int64_t mp,int64_t mn,double* out,Trace* trace) {
    std::array<int,S> first_board{}; std::copy(board,board+S,first_board.begin());
    if(side==-1) first_board=opposite(first_board);
    std::array<std::array<int,S>,2> boards{first_board,opposite(first_board)};
    const double* w=m.weights.data();
    const double* bias=w+N*H;
    std::array<double,H+17> input{}; std::array<double,32> first{},second{};
    std::array<double,64> h0{},h1{}; std::array<double,128> tail{}; std::array<double,3> logits{};
    for(int view=0;view<2;++view) {
        bool mirror; auto ids=features(m,boards[view],mirror); std::array<double,H> front{};
        for(int id:ids) {
#ifdef JUNGLE_SIMD
            jungle_row_add(front.data(),w+id*H,H,false,m.simd_enabled);
#else
            for(int j=0;j<H;++j) front[j]+=w[id*H+j];
#endif
        }
        #if defined(JUNGLE_HAS_X86_SIMD) && defined(JUNGLE_SIMD_FRONT)
        if(m.simd_enabled) {
            jungle_simd_front<H>(front.data(),bias,FRONT,front.data(),input.data()+view*(H/2));
        } else
        #endif
        {
            for(int j=0;j<H;++j) front[j]=std::clamp(front[j]+bias[j],0.,FRONT);
            for(int j=0;j<H/2;++j) input[view*(H/2)+j]=front[j]*front[H/2+j]/4.;
        }
        if(trace) {
            trace->count[view]=int(ids.size()); trace->mirrored[view]=mirror;
            std::copy(ids.begin(),ids.end(),trace->ids[view]); std::copy(front.begin(),front.end(),trace->front[view]);
        }
    }
    context_block(input.data()+H,mp,ply); context_block(input.data()+H+7,mn,nc);
    const double* fc0=bias+H; const double* b0=fc0+32*(H+17); const double* fc1=b0+32;
    const double* b1=fc1+32*64; const double* fc2=b1+32; const double* b2=fc2+3*128;
    affine_layer(m,fc0,b0,input.data(),32,H+17,first.data()); activate(first.data(),h0.data(),2.);
    affine_layer(m,fc1,b1,h0.data(),32,64,second.data()); activate(second.data(),h1.data(),1.);
    std::copy(h0.begin(),h0.end(),tail.begin()); std::copy(h1.begin(),h1.end(),tail.begin()+64);
    affine_layer(m,fc2,b2,tail.data(),3,128,logits.data()); double skip=first[30]-first[31]; logits[0]+=skip; logits[1]-=skip;
    double maximum=*std::max_element(logits.begin(),logits.end()),total=0.;
    for(int i=0;i<3;++i) { if(!std::isfinite(logits[i])) throw std::runtime_error("nonfinite inference"); out[i]=std::exp(logits[i]-maximum); total+=out[i]; }
    for(int i=0;i<3;++i) out[i]/=total;
    if(trace) {
        std::copy(input.begin(),input.begin()+H,trace->product); std::copy(input.begin()+H,input.end(),trace->context);
        std::copy(first.begin(),first.end(),trace->first); std::copy(h0.begin(),h0.end(),trace->h0);
        std::copy(h1.begin(),h1.end(),trace->h1); std::copy(logits.begin(),logits.end(),trace->logits);
        std::copy(out,out+3,trace->probabilities);
    }
}
} // namespace

extern "C" {
#ifdef JUNGLE_PRECISION
int jungle_precision_mode() { return JUNGLE_PRECISION; }
const char* jungle_precision_abi() { return "jungle-f64-acc-typed-dense-v1"; }
#endif
const char* jungle_terra_abi() { return "jungle-terra-native-f64-v1"; }
size_t jungle_terra_trace_size() { return sizeof(Trace); }
void* jungle_terra_create(const double* weights,size_t nw,const uint32_t* table,size_t nt,char* err,size_t ne) {
    try { return new Model(weights,nw,table,nt); } catch(const std::exception& e) { error(err,ne,e.what()); return nullptr; }
}
void jungle_terra_destroy(void* model) { delete static_cast<Model*>(model); }
int jungle_terra_evaluate(void* model,const int* board,int n,int side,int64_t ply,int64_t nc,int64_t mp,int64_t mn,
                          double* out,Trace* trace,char* err,size_t ne) {
    try {
        if(!model || !out) throw std::runtime_error("null evaluator");
        validate(board,n,side,ply,nc,mp,mn); evaluate(*static_cast<Model*>(model),board,side,ply,nc,mp,mn,out,trace); return 0;
    } catch(const std::exception& e) { error(err,ne,e.what()); return 1; }
}
int jungle_terra_benchmark(void* model,const int* board,int n,int side,int64_t ply,int64_t nc,int64_t mp,int64_t mn,
                          int repeats,double* seconds,double* out,char* err,size_t ne) {
    try {
        if(!model || !out || !seconds || repeats<1 || repeats>100000) throw std::runtime_error("invalid benchmark request");
        validate(board,n,side,ply,nc,mp,mn);
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<repeats;++i) evaluate(*static_cast<Model*>(model),board,side,ply,nc,mp,mn,out,nullptr);
        *seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        return 0;
    } catch(const std::exception& e) { error(err,ne,e.what()); return 1; }
}
}
