const char* jungle_terra_acc_abi() { return "j30-int16-int32-acc-v1"; }
size_t jungle_terra_acc_stats_size() { return sizeof(JungleAccStats); }
size_t j30_trace_size() { return sizeof(Trace); }
const char* j30_backend() { return jq::fastest().name; }
int j30_diagnostic() {
#ifdef JQ_DIAGNOSTIC
    return 1;
#else
    return 0;
#endif
}
void* j30_create(const int16_t* q,size_t nq,const double* s,size_t ns,
                 const double* tail,size_t nw,const uint32_t* table,size_t nt,
                 int mode,char* err,size_t ne) {
    try {
        uint16_t one=1;
        if(!q || nq!=N*H || !s || ns!=H || (mode!=0 && mode!=1) ||
           *reinterpret_cast<const unsigned char*>(&one)!=1)
            throw std::runtime_error("incorrect front layout, mode or endian");
#ifdef JQ_AVX2
        if(!jungle_simd_available()) throw std::runtime_error("AVX2 unavailable");
#endif
        return new AccModel(q,s,tail,nw,table,nt,mode!=0);
    } catch(const std::exception& e) { error(err,ne,e.what()); return nullptr; }
}
void j30_destroy(void* model) { delete static_cast<AccModel*>(model); }
#ifdef JQ_DIAGNOSTIC
int j30_raw(void* context,int32_t* out,size_t n) {
    if(!context || !out || n!=2*H) return 1;
    try { static_cast<Accumulator*>(context)->raw(out); return 0; }
    catch(...) { return 1; }
}
#endif

