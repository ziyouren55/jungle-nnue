#pragma once
#include <cstdint>
#define JUNGLE_EXCHANGE_KEYS(X) X(checks) X(triggers) X(stand_pats) X(stand_pat_cutoffs) X(captures) X(capture_nodes) X(limit_leaves) X(extension_nodes)
struct JungleExchangeCounts {
#define EXCHANGE_FIELD(k) int64_t k;
JUNGLE_EXCHANGE_KEYS(EXCHANGE_FIELD)
#undef EXCHANGE_FIELD
};
struct JungleExchangeStats { int64_t enabled,capture_extra,total_extra; JungleExchangeCounts totals,iterations[64]; };
