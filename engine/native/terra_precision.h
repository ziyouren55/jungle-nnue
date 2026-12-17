// Independent mixed precision: exact F64 feature accumulator, typed dense layers.
#pragma once
#include <type_traits>
#if JUNGLE_PRECISION != 32 && JUNGLE_PRECISION != 8 && JUNGLE_PRECISION != 16
#error Unsupported precision
#endif
struct JunglePrecisionLayer {
    int rows,cols;
#if JUNGLE_PRECISION == 32
    std::vector<float> packed,bias;
#else
    using Integer=std::conditional_t<JUNGLE_PRECISION==8,int8_t,int16_t>;
    static constexpr int high=JUNGLE_PRECISION==8?127:32767;
    std::vector<Integer> packed;
    std::vector<double> scales,bias;
#endif
    JunglePrecisionLayer(const double* w,const double* b,int r,int c):rows(r),cols(c),packed(r*c),bias(b,b+r) {
#if JUNGLE_PRECISION != 32
        scales.resize(r);
        for(int i=0;i<r;++i) {
            double maximum=0.;for(int j=0;j<c;++j) maximum=std::max(maximum,std::abs(w[i*c+j]));
            scales[i]=std::max(maximum/high,std::numeric_limits<double>::min());
            for(int j=0;j<c;++j) packed[j*r+i]=Integer(std::clamp(std::nearbyint(w[i*c+j]/scales[i]),double(-high),double(high)));
        }
#else
        for(int j=0;j<c;++j) for(int i=0;i<r;++i) packed[j*r+i]=float(w[i*c+j]);
#endif
    }
#if JUNGLE_PRECISION == 32 && defined(JUNGLE_HAS_X86_SIMD)
    __attribute__((target("avx2"))) void vector_evaluate(const float* x,double* out) const {
        int i=0;
        for(;i+8<=rows;i+=8) {
            auto sum=_mm256_setzero_ps();
            for(int j=0;j<cols;++j) sum=_mm256_add_ps(sum,_mm256_mul_ps(_mm256_loadu_ps(packed.data()+j*rows+i),_mm256_set1_ps(x[j])));
            float result[8];_mm256_storeu_ps(result,_mm256_add_ps(sum,_mm256_loadu_ps(bias.data()+i)));
            for(int k=0;k<8;++k) out[i+k]=result[k];
        }
        for(;i<rows;++i) { float sum=0.;for(int j=0;j<cols;++j) sum+=packed[j*rows+i]*x[j];out[i]=sum+bias[i]; }
    }
#endif
    void evaluate(const double* x,double* out,bool vector) const {
#if JUNGLE_PRECISION == 32
        std::array<float,529> input{};for(int j=0;j<cols;++j) input[j]=float(x[j]);
#if defined(JUNGLE_HAS_X86_SIMD)
        if(vector) { vector_evaluate(input.data(),out);return; }
#endif
        for(int i=0;i<rows;++i) { float sum=0.;for(int j=0;j<cols;++j) sum+=packed[j*rows+i]*input[j];out[i]=sum+bias[i]; }
#else
        double maximum=0.;for(int j=0;j<cols;++j) maximum=std::max(maximum,std::abs(x[j]));
        double scale=std::max(maximum/high,std::numeric_limits<double>::min());
        std::array<int32_t,529> input{};
        for(int j=0;j<cols;++j) input[j]=int32_t(std::clamp(std::nearbyint(x[j]/scale),double(-high),double(high)));
        // 529 * 32767^2 < 2^40: int64 is safe for both supported integer modes.
        for(int i=0;i<rows;++i) { int64_t sum=0;for(int j=0;j<cols;++j) sum+=int64_t(packed[j*rows+i])*input[j];out[i]=double(sum)*scales[i]*scale+bias[i]; }
#endif
        (void)vector;
    }
};
