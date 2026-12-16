#pragma once
#include <cstdint>
struct JungleLmrCounts {
    int64_t examined,eligible,completed,subtree_nodes,outermost_nodes,alpha_improvements,beta_cutoffs,best_changes;
};
struct JungleLmrProfile { JungleLmrCounts by_depth[65]; };
namespace {
thread_local JungleLmrProfile last_lmr_profile{};
struct LmrScope {
    JungleLmrCounts& count; const int64_t& nodes; int& nesting; int64_t before; bool active,outer;
    LmrScope(JungleLmrCounts& c,const int64_t& n,int& level,bool eligible)
        :count(c),nodes(n),nesting(level),before(n),active(eligible),outer(eligible && !level) {
        if(active) { ++count.eligible; ++nesting; }
    }
    ~LmrScope() { if(active) { count.subtree_nodes+=nodes-before; if(outer)count.outermost_nodes+=nodes-before; --nesting; } }
};
}
