// Included inside the private copy of terra_acc_f64.cpp.
static_assert(jq::rows==N && jq::width==H && ACTIVE==jq::active);
static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
static_assert(sizeof(jq::Sum)==2048);
struct AccModel : Model {
    std::vector<int16_t> codes;
    std::array<double,H> scale;
    bool delta;

    AccModel(const int16_t* q, const double* s, const double* tail, size_t count,
             const uint32_t* table, size_t nt, bool use_delta)
        : Model(tail,count,table,nt), codes(q,q+N*H), delta(use_delta) {
        if(std::find(codes.begin(),codes.end(),INT16_MIN)!=codes.end())
            throw std::runtime_error("invalid int16 code");
        for(int i=0;i<H;++i) {
            int exponent=0;
            if(!std::isfinite(s[i]) || std::frexp(s[i],&exponent)!=.5 ||
               exponent < -999 || exponent > 980)
                throw std::runtime_error("invalid column scale");
            scale[i]=s[i];
        }
    }
};

#ifdef JQ_AVX2
// Accumulate the complete row-major table without expanding it in memory.
__attribute__((target("avx2"))) inline void add_rows(
        jq::Sum& sum,const int16_t* weights,const int* rows,int n,bool subtract) {
    for(int i=0;i<n;++i)
        jq::avx2(sum.data(),weights+rows[i]*H,subtract);
}
__attribute__((target("avx2"))) inline void front_layer(
        const jq::Sum& raw,const double* scale,const double* bias,double* front,double* product) {
    const auto zero=_mm256_setzero_pd(), top=_mm256_set1_pd(FRONT), quarter=_mm256_set1_pd(.25);
    for(int j=0;j<H/2;j+=4) {
        __m256d v[2];
        for(int k=0;k<2;++k) {
            int i=j+k*H/2;
            auto x=_mm256_cvtepi32_pd(_mm_loadu_si128(reinterpret_cast<const __m128i*>(raw.data()+i)));
            x=_mm256_add_pd(_mm256_mul_pd(x,_mm256_loadu_pd(scale+i)),_mm256_loadu_pd(bias+i));
            v[k]=_mm256_min_pd(top,_mm256_max_pd(zero,x));
            _mm256_storeu_pd(front+i,v[k]);
        }
        _mm256_storeu_pd(product+j,_mm256_mul_pd(_mm256_mul_pd(v[0],v[1]),quarter));
    }
}
#else
inline void add_rows(jq::Sum& sum,const int16_t* weights,const int* rows,int n,bool subtract) {
    for(int i=0;i<n;++i) jq::scalar(sum.data(),weights+rows[i]*H,subtract);
}
inline void front_layer(const jq::Sum& raw,const double* scale,const double* bias,
                        double* front,double* product) {
    for(int j=0;j<H;++j) front[j]=std::clamp(double(raw[j])*scale[j]+bias[j],0.,FRONT);
    for(int j=0;j<H/2;++j) product[j]=front[j]*front[j+H/2]/4.;
}
#endif

