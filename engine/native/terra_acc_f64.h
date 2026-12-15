#pragma once
#include <cstddef>
#include <cstdint>
struct JungleAccStats {
    int64_t pushes, pops, frames_ready, full_views, delta_views, mirror_refreshes, fallback_refreshes;
    int64_t full_rows, delta_rows, unsafe_rows, feature_extractions, copy_bytes, state_copy_bytes;
    int64_t peak_frames, safe_columns, unsafe_columns, restored;
};
extern "C" {
void* jungle_terra_acc_create(void*, const int*, int, int, int64_t, int64_t, int64_t, int64_t, int, char*, size_t);
void jungle_terra_acc_destroy(void*);
int jungle_terra_acc_push(void*, const int*, int, int, int64_t, int64_t, int64_t, int64_t, char*, size_t);
int jungle_terra_acc_pop(void*, char*, size_t);
int jungle_terra_acc_evaluate(void*, double*, void*, char*, size_t);
int jungle_terra_acc_stats(void*, JungleAccStats*, char*, size_t);
}
