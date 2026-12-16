#pragma once
#include <cstddef>
#include <cstdint>
struct JungleTTProfile {
    int64_t hash_calls, hash_ns, key_calls, key_ns, probe_calls, probe_ns;
    int64_t store_calls, store_ns, hint_calls, hint_ns, key_bytes;
};
extern "C" {
const char* jungle_search_tt_profile_abi();
size_t jungle_search_tt_profile_size();
int jungle_search_tt_profile_last(JungleTTProfile*);
}
