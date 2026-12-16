// Only numerical kernels change; E4a search and extension policy are inherited.
#define jungle_search_abi jungle_search_scalar_den_abi
#include "search_direct_den_acc_f64.cpp"
#undef jungle_search_abi
extern "C" const char* jungle_search_abi() { return "jungle-search-native-acc-history-direct-den-simd-f64-v1"; }
