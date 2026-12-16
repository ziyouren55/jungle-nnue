#pragma once
#include <cstddef>
#include <cstdint>
struct JungleHistoryStats {
    int64_t enabled, ordered_nodes, scored_quiets, nonzero_quiets, rewards, penalties;
    int64_t beta_cutoffs, first_move_cutoffs, cutoff_index_sum, max_abs_score;
};
extern "C" {
const char* jungle_search_history_abi();
size_t jungle_search_history_stats_size();
int jungle_search_history_last_stats(JungleHistoryStats*);
}
