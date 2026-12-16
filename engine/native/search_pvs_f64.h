#pragma once
#include <cstddef>
#include <cstdint>
struct JunglePvsStats {
    int64_t enabled, scout_calls, fail_highs, fail_lows, researches, fallbacks;
    int64_t full_window_nodes, scout_window_nodes, research_nodes;
};
extern "C" {
const char* jungle_search_pvs_abi();
size_t jungle_search_pvs_stats_size();
int jungle_search_pvs_last_stats(JunglePvsStats*);
}
