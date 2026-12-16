#pragma once
#include <cstddef>
#include <cstdint>
struct JungleAspirationStats {
    int64_t enabled, root_calls, window_calls, fail_highs, fail_lows, researches, fallbacks;
    int64_t full_window_nodes, window_nodes, research_nodes;
};
extern "C" {
const char* jungle_search_aspiration_abi();
size_t jungle_search_aspiration_stats_size();
int jungle_search_aspiration_last_stats(JungleAspirationStats*);
}
