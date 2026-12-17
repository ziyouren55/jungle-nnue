// Float64 SIMD across independent outputs: each lane keeps scalar operation order.
#pragma once
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define JUNGLE_HAS_X86_SIMD 1
#endif
inline bool jungle_simd_available() {
#if defined(JUNGLE_HAS_X86_SIMD) && !defined(JUNGLE_SIMD_FORCE_SCALAR)
    __builtin_cpu_init(); return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}
#if defined(JUNGLE_HAS_X86_SIMD)
__attribute__((target("avx2"))) inline void jungle_simd_add(double* out,const double* row,int n,bool subtract) {
    int j=0;
    for(;j+4<=n;j+=4) {
        auto a=_mm256_loadu_pd(out+j),b=_mm256_loadu_pd(row+j);
        _mm256_storeu_pd(out+j,subtract?_mm256_sub_pd(a,b):_mm256_add_pd(a,b));
    }
    for(;j<n;++j) { if(subtract) out[j]-=row[j]; else out[j]+=row[j]; }
}
#ifdef JUNGLE_SIMD_FRONT
// raw and front may alias. Read both halves before writing either.
// Keep the computed value as operand two on ties (including negative zero).
template<int H>
__attribute__((target("avx2"))) inline void jungle_simd_front(
        const double* raw, const double* bias, double ceiling, double* front, double* product) {
    static_assert(H%8==0);
    const auto zero=_mm256_setzero_pd(), top=_mm256_set1_pd(ceiling), quarter=_mm256_set1_pd(.25);
    for(int j=0;j<H/2;j+=4) {
        const auto a=_mm256_add_pd(_mm256_loadu_pd(raw+j),_mm256_loadu_pd(bias+j));
        const auto b=_mm256_add_pd(_mm256_loadu_pd(raw+H/2+j),_mm256_loadu_pd(bias+H/2+j));
        const auto lo=_mm256_min_pd(top,_mm256_max_pd(zero,a));
        const auto hi=_mm256_min_pd(top,_mm256_max_pd(zero,b));
        _mm256_storeu_pd(front+j,lo);
        _mm256_storeu_pd(front+H/2+j,hi);
        _mm256_storeu_pd(product+j,_mm256_mul_pd(_mm256_mul_pd(lo,hi),quarter));
    }
}
#endif
// packed[j * rows + i] is original w[i * cols + j]. No horizontal reduction.
__attribute__((target("avx2"))) inline void jungle_simd_affine(const double* packed,const double* bias,const double* x,int rows,int cols,double* out) {
    int i=0;
#ifdef JUNGLE_SIMD_BLOCK
    // Reuse each broadcast across four independent sums, preserving column order.
    for(;i+16<=rows;i+=16) {
        __m256d sum[4]={};
        for(int j=0;j<cols;++j) {
            const auto input=_mm256_set1_pd(x[j]);
            for(int k=0;k<4;++k)
                sum[k]=_mm256_add_pd(sum[k],_mm256_mul_pd(_mm256_loadu_pd(packed+j*rows+i+4*k),input));
        }
        for(int k=0;k<4;++k)
            _mm256_storeu_pd(out+i+4*k,_mm256_add_pd(sum[k],_mm256_loadu_pd(bias+i+4*k)));
    }
#endif
    for(;i+4<=rows;i+=4) {
        auto sum=_mm256_setzero_pd();
        for(int j=0;j<cols;++j) sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_loadu_pd(packed+j*rows+i),_mm256_set1_pd(x[j])));
        _mm256_storeu_pd(out+i,_mm256_add_pd(sum,_mm256_loadu_pd(bias+i)));
    }
    for(;i<rows;++i) { double sum=0.; for(int j=0;j<cols;++j) sum+=packed[j*rows+i]*x[j]; out[i]=sum+bias[i]; }
}
#endif
inline void jungle_row_add(double* out,const double* row,int n,bool subtract,bool enabled) {
#if defined(JUNGLE_HAS_X86_SIMD)
    if(enabled) { jungle_simd_add(out,row,n,subtract); return; }
#endif
    (void)enabled;
    for(int j=0;j<n;++j) { if(subtract) out[j]-=row[j]; else out[j]+=row[j]; }
}
