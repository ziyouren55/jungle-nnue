#pragma once
#include <cstddef>
#include <cstdint>
struct JungleDenCounts { int64_t checks, triggers, own_threats, opponent_threats, nodes, limit_leaves; };
struct JungleDenStats { int64_t enabled, extra; JungleDenCounts totals, iterations[64]; };
extern "C" {
const char* jungle_search_direct_den_abi();
size_t jungle_search_direct_den_stats_size();
int jungle_search_direct_den_last_stats(JungleDenStats*);
}
