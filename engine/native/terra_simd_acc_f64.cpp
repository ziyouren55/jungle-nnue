#define JUNGLE_SIMD
#include "terra_acc_f64.cpp"
extern "C" {
const char* jungle_terra_simd_abi() { return "jungle-terra-simd-exact-f64-v1"; }
const char* jungle_terra_simd_backend() { return jungle_simd_available()?"avx2":"scalar"; }
// Exercise arbitrary row/column tails without changing production model dimensions.
int jungle_terra_simd_test_affine(const double* packed,const double* bias,const double* x,int rows,int cols,double* out) {
    if(!packed || !bias || !x || !out || rows<1 || cols<1 || rows>64 || cols>1024) return 1;
#ifdef JUNGLE_HAS_X86_SIMD
    if(jungle_simd_available()) { jungle_simd_affine(packed,bias,x,rows,cols,out); return 0; }
#endif
    for(int i=0;i<rows;++i) { double sum=0.; for(int j=0;j<cols;++j) sum+=packed[j*rows+i]*x[j]; out[i]=sum+bias[i]; }
    return 0;
}
}
