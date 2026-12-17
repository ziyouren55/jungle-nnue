#pragma once
constexpr int EXP_FLAGS=JUNGLE_ENGINE_ALL;
struct ExploreStats { int64_t capture_updates, continuation_updates, counter_updates, counter_hits, see_calls, lmr_candidates, lmr_researches, shadow_evals, futility_candidates, futility_unsafe, razor_candidates, razor_unsafe, prob_candidates, prob_unsafe, null_candidates, singular_candidates; };
thread_local ExploreStats last_explore_stats{};
int exchange_gain(const Position& p,int square,int left) {
    int winner; if(!left || fixed(p,winner)) return 0;
    int best=0;
    for(Move m:moves(p)) if(m.target==square && p.board[square]) {
        Position child=p; int gain=100*std::abs(p.board[square]); push(child,m);
        best=std::max(best,gain-exchange_gain(child,square,left-1));
    }
    return best;
}
int exchange_score(const Position& p,Move m) {
    Position child=p;int gain=100*std::abs(p.board[m.target]);push(child,m);
    return gain-exchange_gain(child,m.target,16);
}
