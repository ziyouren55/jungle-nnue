// E2b diagnostic only. Include the unchanged E1b/E2a scalar kernel.
#include "terra_f64.cpp"

namespace {
using Views = std::array<std::vector<int>,2>;
using Input = std::array<double,H+17>;
Views profile_ids(const Model& m,const int* board,int side) {
    std::array<int,S> first{}; std::copy(board,board+S,first.begin());
    if(side==-1) first=opposite(first);
    bool mirror;
    return {features(m,first,mirror),features(m,opposite(first),mirror)};
}
void profile_front(const Model& m,const Views& ids,Input& input) {
    const double* w=m.weights.data(); const double* bias=w+N*H;
    for(int view=0;view<2;++view) {
        std::array<double,H> front{};
        for(int id:ids[view]) for(int j=0;j<H;++j) front[j]+=w[id*H+j];
        for(int j=0;j<H;++j) front[j]=std::clamp(front[j]+bias[j],0.,FRONT);
        for(int j=0;j<H/2;++j) input[view*(H/2)+j]=front[j]*front[H/2+j]/4.;
    }
}
void profile_tail(const Model& m,Input& input,int64_t ply,int64_t nc,int64_t mp,int64_t mn,double* out) {
    std::array<double,32> first{},second{}; std::array<double,64> h0{},h1{};
    std::array<double,128> tail{}; std::array<double,3> logits{};
    context_block(input.data()+H,mp,ply); context_block(input.data()+H+7,mn,nc);
    const double* bias=m.weights.data()+N*H;
    const double* fc0=bias+H; const double* b0=fc0+32*(H+17); const double* fc1=b0+32;
    const double* b1=fc1+32*64; const double* fc2=b1+32; const double* b2=fc2+3*128;
    affine(fc0,b0,input.data(),32,H+17,first.data()); activate(first.data(),h0.data(),2.);
    affine(fc1,b1,h0.data(),32,64,second.data()); activate(second.data(),h1.data(),1.);
    std::copy(h0.begin(),h0.end(),tail.begin()); std::copy(h1.begin(),h1.end(),tail.begin()+64);
    affine(fc2,b2,tail.data(),3,128,logits.data()); double skip=first[30]-first[31]; logits[0]+=skip; logits[1]-=skip;
    double maximum=*std::max_element(logits.begin(),logits.end()),total=0.;
    for(int i=0;i<3;++i) { if(!std::isfinite(logits[i])) throw std::runtime_error("nonfinite profile"); out[i]=std::exp(logits[i]-maximum); total+=out[i]; }
    for(int i=0;i<3;++i) out[i]/=total;
}
}
extern "C" {
const char* jungle_terra_profile_abi() { return "jungle-terra-profile-f64-v1"; }
int jungle_terra_profile(void* model,const int* board,int n,int side,int64_t ply,int64_t nc,int64_t mp,int64_t mn,
                         int repeats,int order,double* seconds,double* out,char* err,size_t ne) {
    try {
        if(!model || !seconds || !out || repeats<1 || repeats>10000 || order<0 || order>3)
            throw std::runtime_error("invalid profile request");
        validate(board,n,side,ply,nc,mp,mn); const auto& m=*static_cast<Model*>(model);
        Views ids=profile_ids(m,board,side); Input input{}; profile_front(m,ids,input);
        for(int i=0;i<4;++i) {
            int phase=(i+order)%4; auto start=std::chrono::steady_clock::now();
            for(int rep=0;rep<repeats;++rep) {
                if(phase==0) evaluate(m,board,side,ply,nc,mp,mn,out,nullptr);
                else if(phase==1) ids=profile_ids(m,board,side);
                else if(phase==2) profile_front(m,ids,input);
                else profile_tail(m,input,ply,nc,mp,mn,out);
                // Retain all input/output work; the barrier itself does no runtime work.
                asm volatile("" : : "g"(input.data()),"g"(out) : "memory");
            }
            seconds[phase]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/repeats;
        }
        profile_tail(m,input,ply,nc,mp,mn,out);
        return 0;
    } catch(const std::exception& e) { error(err,ne,e.what()); return 1; }
}
}
