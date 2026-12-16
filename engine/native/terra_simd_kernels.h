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
// packed[j * rows + i] is original w[i * cols + j]. No horizontal reduction.
__attribute__((target("avx2"))) inline void jungle_simd_affine(const double* packed,const double* bias,const double* x,int rows,int cols,double* out) {
    int i=0;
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
