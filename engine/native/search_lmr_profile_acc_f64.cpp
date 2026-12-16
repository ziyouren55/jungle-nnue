// E5 shadow statistics only: the E4a search remains full depth.
#define JUNGLE_ACCUMULATOR
#define JUNGLE_HISTORY
#define JUNGLE_DIRECT_DEN
#define JUNGLE_LMR_PROFILE
#define jungle_search_abi jungle_search_lmr_parent_abi
#include "search_f64.cpp"
#undef jungle_search_abi
extern "C" {
const char* jungle_search_abi() { return "jungle-search-lmr-shadow-f64-v1"; }
const char* jungle_search_lmr_profile_abi() { return "jungle-lmr-shadow-counts-v1"; }
size_t jungle_search_lmr_profile_size() { return sizeof(JungleLmrProfile); }
int jungle_search_lmr_profile_last(JungleLmrProfile* out) { if(!out)return 1; *out=last_lmr_profile; return 0; }
}
