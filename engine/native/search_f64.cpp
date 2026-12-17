// E2a: reversible scoring0/DRAW/NONE state and the unchanged full-width search.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <list>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>
#if defined(JUNGLE_TT_COMPACT) && !defined(JUNGLE_TT_HASH)
#error JUNGLE_TT_COMPACT requires JUNGLE_TT_HASH
#endif
#if defined(JUNGLE_TT_SAVE) && !defined(JUNGLE_TT_HASH)
#error JUNGLE_TT_SAVE requires JUNGLE_TT_HASH
#endif
#if defined(JUNGLE_TT_PRIORITY) && !defined(JUNGLE_TT_HASH)
#error JUNGLE_TT_PRIORITY requires JUNGLE_TT_HASH
#endif
#ifdef JUNGLE_LMR_PROFILE
#include "search_lmr_profile_f64.h"
#endif
#ifdef JUNGLE_TT_PROFILE
#include "search_tt_profile_f64.h"
#endif
#ifdef JUNGLE_ASPIRATION
#include "search_aspiration_f64.h"
#endif
#ifdef JUNGLE_DIRECT_DEN
#include "search_direct_den_f64.h"
#endif
#ifdef JUNGLE_PVS
#include "search_pvs_f64.h"
#endif
#ifdef JUNGLE_HISTORY
#include "search_history_f64.h"
#endif
#ifdef JUNGLE_ACCUMULATOR
#include "terra_acc_f64.h"
#include <memory>
#endif

extern "C" int jungle_terra_evaluate(void*, const int*, int, int, int64_t, int64_t,
                                      int64_t, int64_t, double*, void*, char*, size_t);
namespace {
constexpr double MATE = 10000.;
constexpr int S = 63, MAX_MOVES = 64, MAX_DEPTH = 64;
using Clock = std::chrono::steady_clock;
struct Move {
    int source, target;
    bool operator==(const Move& b) const { return source == b.source && target == b.target; }
};
struct Position {
    std::array<int, S> board;
    int side;
    int64_t ply, nc, mp, mn;
    bool operator==(const Position& b) const {
        return board == b.board && side == b.side && ply == b.ply && nc == b.nc && mp == b.mp && mn == b.mn;
    }
};
#ifdef JUNGLE_TT_HASH
constexpr uint64_t hash_salt(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
constexpr auto hash_salts() {
    std::array<std::array<uint64_t,17>,S> out{};
    for (int sq=0;sq<S;++sq) for (int pc=0;pc<17;++pc)
        out[sq][pc] = pc==8 ? 0 : hash_salt(uint64_t(17*sq+pc));
    return out;
}
constexpr auto HASH_SALTS = hash_salts();
uint64_t board_hash(const Position& p) {
    uint64_t h=0;
    for (int sq=0;sq<S;++sq) h ^= HASH_SALTS[sq][p.board[sq]+8];
    return h;
}
#endif
enum Reason { MAXIMUM, NODE_BUDGET, TIME_BUDGET, CANCELLED, TERMINAL, PROVEN_WIN, PROVEN_LOSS };
enum Verdict { NONE, DEN, MAX_PLIES, NO_CAPTURE, NO_MOVES };
struct StateResult { Position position; int count; Move moves[MAX_MOVES]; int winner, verdict; };
struct Iteration {
    int depth, length; Move pv[MAX_DEPTH]; double value, seconds, cumulative_seconds;
    int64_t nodes, evaluations, cumulative_nodes;
};
struct Result {
    int depth, length, reason, reached, iterations, restored; Move pv[MAX_DEPTH];
    double value, seconds; int64_t nodes, evaluations, beta_cutoffs, probes, hits, cutoffs, entries, hints;
    Iteration iteration[MAX_DEPTH];
};
struct Cancel { std::atomic<bool> requested{false}; };
void fail(char* out, size_t size, const char* message) { if (out && size) std::snprintf(out, size, "%s", message); }
bool water(int sq) { int x = sq % 7, y = sq / 7; return y >= 3 && y <= 5 && (x == 1 || x == 2 || x == 4 || x == 5); }
int den(int side) { return side > 0 ? 59 : 3; }
bool trap(int sq, int side) { return side > 0 ? (sq == 52 || sq == 58 || sq == 60) : (sq == 10 || sq == 2 || sq == 4); }
void validate(const Position& p) {
    if ((p.side != 1 && p.side != -1) || p.ply < 0 || p.nc < 0 || p.nc > p.ply || p.mp < 0 || p.mn < 0)
        throw std::runtime_error("invalid native position header");
    std::array<bool, 17> seen{};
    for (int sq = 0; sq < S; ++sq) {
        int pc = p.board[sq];
        if (pc < -8 || pc > 8) throw std::runtime_error("invalid native piece");
        if (!pc) continue;
        if (seen[pc + 8] || (water(sq) && std::abs(pc) != 1) || sq == den(pc))
            throw std::runtime_error("invalid native inventory or terrain");
        seen[pc + 8] = true;
    }
    if (p.board[3] > 0 && p.board[59] < 0) throw std::runtime_error("both dens invaded");
}
int fixed(const Position& p, int& winner) {
    if (p.board[3] > 0) { winner = 1; return DEN; }
    if (p.board[59] < 0) { winner = -1; return DEN; }
    winner = 0;
    if (p.mp && p.ply >= p.mp) return MAX_PLIES;
    if (p.mn && p.nc >= p.mn) return NO_CAPTURE;
    return NONE;
}
bool capture(const Position& p, int src, int dst) {
    int a = std::abs(p.board[src]), b = std::abs(p.board[dst]);
    if (water(dst) && (a != 1 || !water(src))) return false;
    if (a == 1 && water(src) && !water(dst)) return false;
    if (trap(dst, p.side)) return true;
    if (a == 1 && b == 8) return true;
    return a >= b && !(a == 8 && b == 1);
}
std::vector<Move> moves(const Position& p) {
    int winner;
    if (fixed(p, winner)) return {};
    std::vector<Move> out; out.reserve(32);
    for (int src = 0; src < S; ++src) {
        int pc = p.board[src];
        if (pc * p.side <= 0) continue;
        for (auto direction : {std::pair<int,int>{-1,0}, {1,0}, {0,-1}, {0,1}}) {
            int dx = direction.first, dy = direction.second, x = src % 7 + dx, y = src / 7 + dy;
            if (x < 0 || x >= 7 || y < 0 || y >= 9) continue;
            int dst = y * 7 + x; bool blocked = false;
            if ((std::abs(pc) == 6 || std::abs(pc) == 7) && water(dst)) {
                while (water(dst)) {
                    if (p.board[dst]) { blocked = true; break; }
                    x += dx; y += dy; dst = y * 7 + x;
                }
            }
            if (blocked || dst == den(p.side) || p.board[dst] * p.side > 0) continue;
            if (water(dst) && std::abs(pc) != 1) continue;
            if (p.board[dst] && !capture(p, src, dst)) continue;
            out.push_back({src, dst});
        }
    }
    std::sort(out.begin(), out.end(), [](Move a, Move b) { return std::tie(a.source,a.target) < std::tie(b.source,b.target); });
    return out;
}
int adjudicate(const Position& p, const std::vector<Move>& ms, int& winner) {
    int verdict = fixed(p, winner);
    if (verdict) return verdict;
    if (ms.empty()) { winner = -p.side; return NO_MOVES; }
    return NONE;
}
struct Undo { int captured; int64_t nc; };
Undo push(Position& p, Move m) {
    if (p.ply == std::numeric_limits<int64_t>::max() || (!p.board[m.target] && p.nc == std::numeric_limits<int64_t>::max()))
        throw std::runtime_error("native counter overflow");
    Undo u{p.board[m.target], p.nc};
    p.board[m.target] = p.board[m.source]; p.board[m.source] = 0;
    p.side = -p.side; ++p.ply; p.nc = u.captured ? 0 : p.nc + 1; return u;
}
void pop(Position& p, Move m, Undo u) {
    p.board[m.source] = p.board[m.target]; p.board[m.target] = u.captured;
    p.side = -p.side; --p.ply; p.nc = u.nc;
}
#ifdef JUNGLE_TT_PROFILE
thread_local JungleTTProfile tt_profile{};
class TTTimer {
    int64_t& total; Clock::time_point begin;
public:
    TTTimer(int64_t& calls,int64_t& ns) : total(ns),begin(Clock::now()) { ++calls; }
    ~TTTimer() { total+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count(); }
};
#endif
struct Key {
#ifdef JUNGLE_TT_COMPACT
    std::array<int8_t,S> board;
#else
    std::array<int,S> board;
#endif
    int side, depth; int64_t ply, nc;
#ifdef JUNGLE_TT_HASH
    uint64_t hash;
#endif
    bool operator==(const Key& b) const { return board == b.board && side == b.side && depth == b.depth && ply == b.ply && nc == b.nc; }
};
struct Hash {
    size_t operator()(const Key& k) const {
#ifdef JUNGLE_TT_PROFILE
        TTTimer timer(tt_profile.hash_calls,tt_profile.hash_ns);
#endif
#ifdef JUNGLE_TT_HASH
#ifdef JUNGLE_TT_HASH_COLLISIONS
        (void)k; return 0;
#else
        return size_t(k.hash);
#endif
#else
        size_t h = 0;
        auto add = [&h](uint64_t v) { h ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        for (int pc : k.board) add(uint64_t(pc + 8));
        add(uint64_t(k.side + 1)); add(uint64_t(k.depth)); add(uint64_t(k.ply)); add(uint64_t(k.nc)); return h;
#endif
    }
};
Key key(const Position& p, int depth
#ifdef JUNGLE_TT_HASH
        , uint64_t hash
#endif
#ifdef JUNGLE_TT_COMPACT
        , const std::array<int8_t,S>& packed
#endif
        ) {
#ifdef JUNGLE_TT_PROFILE
    TTTimer timer(tt_profile.key_calls,tt_profile.key_ns);
#endif
#ifdef JUNGLE_TT_HASH
    auto add = [&hash](uint64_t v) { hash ^= v + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2); };
    add(uint64_t(p.side+1)); add(uint64_t(depth)); add(uint64_t(p.ply)); add(uint64_t(p.nc));
#ifdef JUNGLE_TT_COMPACT
    return {packed, p.side, depth, p.ply, p.nc, hash};
#else
    return {p.board, p.side, depth, p.ply, p.nc, hash};
#endif
#else
    return {p.board, p.side, depth, p.ply, p.nc};
#endif
}
struct Line { double value; std::vector<Move> pv; };
enum Bound { EXACT, LOWER, UPPER };
struct Entry {
    Line line; Bound bound;
#ifdef JUNGLE_TT_SAVE
    Entry(const Line& value, Bound kind) : line(value), bound(kind) {}
#endif
};
struct Stop {};
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
#include "search_explore.h"
#endif
#ifdef JUNGLE_TT_PRIORITY
constexpr int MAX_TT_DEPTH=3*MAX_DEPTH+2;
struct PriorityStats { int64_t admitted, rejected, evicted, queued, max_admitted_depth; };
thread_local PriorityStats last_priority_stats{};
#endif
#ifdef JUNGLE_DIRECT_DEN
thread_local JungleDenStats last_den_stats{};
bool immediate_den(const Position& p,int side) {
    if (side>0) return p.board[2]>0 || p.board[4]>0 || p.board[10]>0;
    return p.board[52]<0 || p.board[58]<0 || p.board[60]<0;
}
JungleDenCounts difference(JungleDenCounts a,JungleDenCounts b) {
    return {a.checks-b.checks,a.triggers-b.triggers,a.own_threats-b.own_threats,
            a.opponent_threats-b.opponent_threats,a.nodes-b.nodes,a.limit_leaves-b.limit_leaves};
}
#endif
#ifdef JUNGLE_ASPIRATION
thread_local JungleAspirationStats last_aspiration_stats{};
#endif
#ifdef JUNGLE_PVS
thread_local JunglePvsStats last_pvs_stats{};
struct ResearchStep {
    int& level;
    explicit ResearchStep(int& value) : level(value) { ++level; }
    ~ResearchStep() { --level; }
};
#endif
#ifdef JUNGLE_HISTORY
thread_local JungleHistoryStats last_history_stats{};
constexpr int HISTORY_LIMIT = 16384;
#endif
#ifdef JUNGLE_ACCUMULATOR
thread_local JungleAccStats last_acc_stats{};
struct AccStep {
    void* context;
    AccStep(void* c,const Position& p) : context(c) {
        char err[256]{};
        if(jungle_terra_acc_push(c,p.board.data(),S,p.side,p.ply,p.nc,p.mp,p.mn,err,sizeof(err))) throw std::runtime_error(err);
    }
    ~AccStep() {
        char err[256]{};
        if(jungle_terra_acc_pop(context,err,sizeof(err))) std::terminate();
    }
};
#endif
class Search {
    void* model; Position p, original; int max_depth, capacity; int64_t max_nodes;
    double limit; bool ordering, forced_loss; Cancel* cancel; Clock::time_point start;
    std::unordered_map<Key, Entry, Hash> table; std::list<Key> fifo;
    std::unordered_map<Key, Move, Hash> hints; std::list<Key> hint_fifo;
    Result& r;
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
    ExploreStats explore{};
    std::array<Move,MAX_DEPTH> previous_move{};
    std::array<int,MAX_DEPTH> previous_piece{};
#if JUNGLE_ENGINE_ALL & 1
    int capture_history[2][8][8][S]{};
#endif
#if JUNGLE_ENGINE_ALL & 2
    int continuation[2][8][8][S]{};
#endif
#if JUNGLE_ENGINE_ALL & 4
    Move counter_move[2][8][S]{};
#endif
    void reward(int& score,int bonus) {
        score=int(std::clamp(int64_t(score)+bonus-int64_t(score)*std::abs(bonus)/16384,int64_t(-16384),int64_t(16384)));
    }
    int capture_score(Move m) const {
        if(m.source<0 || m.source>=S || m.target<0 || m.target>=S) throw std::runtime_error("invalid ranked move");
        int score=1024*std::abs(p.board[m.target]);
#if JUNGLE_ENGINE_ALL & 1
        if(p.board[m.target]) score+=capture_history[p.side>0?0:1][std::abs(p.board[m.source])-1][std::abs(p.board[m.target])-1][m.target];
#endif
        return score;
    }
    int continuation_score(Move m,int distance) const {
#if JUNGLE_ENGINE_ALL & 2
        if(distance && quiet(m)) return continuation[p.side>0?0:1][std::abs(previous_piece[distance-1])-1][std::abs(p.board[m.source])-1][m.target];
#else
        (void)m;(void)distance;
#endif
        return 0;
    }
    Move counter(int distance) const {
#if JUNGLE_ENGINE_ALL & 4
        if(distance) return counter_move[p.side>0?0:1][std::abs(previous_piece[distance-1])-1][previous_move[distance-1].target];
#else
        (void)distance;
#endif
        return {-1,-1};
    }
    void capture_reward(Move m,int bonus) {
#if JUNGLE_ENGINE_ALL & 1
        if(p.board[m.target]) { reward(capture_history[p.side>0?0:1][std::abs(p.board[m.source])-1][std::abs(p.board[m.target])-1][m.target],bonus);++explore.capture_updates; }
#else
        (void)m;(void)bonus;
#endif
    }
    void continuation_reward(Move m,int distance,int bonus) {
#if JUNGLE_ENGINE_ALL & 2
        if(distance) { reward(continuation[p.side>0?0:1][std::abs(previous_piece[distance-1])-1][std::abs(p.board[m.source])-1][m.target],bonus);++explore.continuation_updates; }
#else
        (void)m;(void)distance;(void)bonus;
#endif
    }
#endif
#ifdef JUNGLE_TT_PRIORITY
    std::array<std::list<Key>,MAX_TT_DEPTH+1> depth_fifo;
    int shallowest=MAX_TT_DEPTH+1;
    PriorityStats priority_stats{};
#endif
#ifdef JUNGLE_TT_HASH
    uint64_t position_hash;
#endif
#ifdef JUNGLE_TT_COMPACT
    std::array<int8_t,S> packed_board;
#endif
    Key lookup_key(int depth) const {
#ifdef JUNGLE_TT_HASH
#ifdef JUNGLE_TT_HASH_DEBUG
        if (position_hash != board_hash(p)) throw std::runtime_error("incremental TT hash differs");
#ifdef JUNGLE_TT_COMPACT
        for (int sq=0;sq<S;++sq) if (packed_board[sq]!=p.board[sq])
            throw std::runtime_error("compact TT board differs");
#endif
#endif
        return key(p,depth,position_hash
#ifdef JUNGLE_TT_COMPACT
                   , packed_board
#endif
                   );
#else
        return key(p,depth);
#endif
    }
    void update_hash(Move m, int pc, int captured) {
#ifdef JUNGLE_TT_HASH
        position_hash ^= HASH_SALTS[m.source][pc+8] ^ HASH_SALTS[m.target][captured+8] ^ HASH_SALTS[m.target][pc+8];
#else
        (void)m; (void)pc; (void)captured;
#endif
    }
    Undo advance(Move m) {
        Undo u=push(p,m); update_hash(m,p.board[m.target],u.captured);
#ifdef JUNGLE_TT_COMPACT
        packed_board[m.source]=0; packed_board[m.target]=int8_t(p.board[m.target]);
#endif
        return u;
    }
    void restore(Move m, Undo u) {
        pop(p,m,u); update_hash(m,p.board[m.source],u.captured);
#ifdef JUNGLE_TT_COMPACT
        packed_board[m.source]=int8_t(p.board[m.source]); packed_board[m.target]=int8_t(u.captured);
#endif
    }
#ifdef JUNGLE_DIRECT_DEN
    int den_extra, iteration_extra=0;
    JungleDenStats den_stats{};
#endif
#ifdef JUNGLE_ASPIRATION
    bool aspiration_enabled, window_active=false, root_research=false;
    JungleAspirationStats aspiration_stats{};
    Line root(int depth) {
        const double infinity=std::numeric_limits<double>::infinity();
        const bool use_window=aspiration_enabled && r.depth>0 && std::isfinite(r.value) && std::abs(r.value)<=1.;
        const double center=r.value;
        double width=.125;
        root_research=false;
        for (;;) {
            window_active=use_window && width<2.;
            double alpha=window_active ? center-width : -infinity;
            double beta=window_active ? center+width : infinity;
            ++aspiration_stats.root_calls;
            if (window_active) ++aspiration_stats.window_calls;
#ifdef JUNGLE_DIRECT_DEN
            Line line=visit(depth,alpha,beta,0,false,iteration_extra);
#else
            Line line=visit(depth,alpha,beta,0);
#endif
            if (!window_active || (line.value>alpha && line.value<beta)) {
                window_active=false; root_research=false; return line;
            }
            if (line.value<=alpha) ++aspiration_stats.fail_lows; else ++aspiration_stats.fail_highs;
            ++aspiration_stats.researches; root_research=true; width*=2.;
            if (width>=2.) ++aspiration_stats.fallbacks;
        }
    }
#endif
#ifdef JUNGLE_PVS
    bool pvs_enabled;
    int research_level=0;
    JunglePvsStats pvs_stats{};
#endif
#ifdef JUNGLE_HISTORY
    bool history_enabled;
    std::array<std::array<std::array<int, S>, 8>, 2> history{};
    JungleHistoryStats history_stats{};
    bool quiet(Move m) const { return !p.board[m.target] && m.target != den(-p.side); }
    int history_score(Move m) const {
        return quiet(m) ? history[p.side > 0 ? 0 : 1][std::abs(p.board[m.source])-1][m.target] : 0;
    }
    void update_history(Move m, int bonus) {
        auto& score = history[p.side > 0 ? 0 : 1][std::abs(p.board[m.source])-1][m.target];
        int64_t next = int64_t(score) + bonus - int64_t(score)*std::abs(bonus)/HISTORY_LIMIT;
        score = int(std::clamp(next, int64_t(-HISTORY_LIMIT), int64_t(HISTORY_LIMIT)));
        if (bonus > 0) ++history_stats.rewards; else ++history_stats.penalties;
        history_stats.max_abs_score = std::max(history_stats.max_abs_score, int64_t(std::abs(score)));
    }
#endif
#ifdef JUNGLE_ACCUMULATOR
    std::unique_ptr<void,void(*)(void*)> accumulator{nullptr,jungle_terra_acc_destroy};
#endif
#ifdef JUNGLE_LMR_PROFILE
    int lmr_nesting=0;
    bool lmr_candidate(Move m,int depth,int distance,int index,double alpha,double beta) const {
        if (depth<3 || !distance || index<4 || !quiet(m) || history_score(m)>0
            || !std::isfinite(alpha) || !std::isfinite(beta)) return false;
        auto hint=hints.find(lookup_key(0)); if(hint!=hints.end() && hint->second==m) return false;
        for(int sq:{m.source,m.target}) if(sq/7<=1 || sq/7>=7 || water(sq) || trap(sq,1) || trap(sq,-1)) return false;
        if(std::abs(m.target-m.source)!=1 && std::abs(m.target-m.source)!=7) return false;
        if((p.mp && p.mp-p.ply<=8) || (p.mn && p.mn-p.nc<=8)) return false;
        return !immediate_den(p,1) && !immediate_den(p,-1);
    }
#endif
    double seconds() const { return std::chrono::duration<double>(Clock::now() - start).count(); }
    void save(int depth, const Line& line, Bound bound) {
#ifdef JUNGLE_TT_PROFILE
        TTTimer timer(tt_profile.store_calls,tt_profile.store_ns);
#endif
        if (ordering && !line.pv.empty()) {
#ifdef JUNGLE_TT_SAVE
            Key k=lookup_key(0); auto [it,inserted]=hints.try_emplace(k,line.pv.front());
            if (!inserted) it->second=line.pv.front();
            else {
                size_t cap=capacity ? size_t(capacity) : 50000;
                if (hints.size()>cap) { hints.erase(hint_fifo.front()); hint_fifo.pop_front(); }
                hint_fifo.push_back(k);
            }
#else
            Key k = lookup_key(0); auto it = hints.find(k);
            if (it != hints.end()) it->second = line.pv.front();
            else {
                size_t cap = capacity ? size_t(capacity) : 50000;
                if (hints.size() >= cap) { hints.erase(hint_fifo.front()); hint_fifo.pop_front(); }
                hints.emplace(k, line.pv.front()); hint_fifo.push_back(k);
            }
#endif
        }
        if (!capacity) return;
#ifdef JUNGLE_TT_SAVE
        Key k=lookup_key(depth); auto [it,inserted]=table.try_emplace(k,line,bound);
        if (!inserted) {
            if (it->second.bound!=EXACT || bound==EXACT) it->second={line,bound};
        } else {
            if (table.size()>size_t(capacity)) { table.erase(fifo.front()); fifo.pop_front(); }
            fifo.push_back(k);
        }
#else
        Key k = lookup_key(depth); auto it = table.find(k);
        if (it != table.end()) {
            if (it->second.bound != EXACT || bound == EXACT) it->second = {line, bound};
        } else {
#ifdef JUNGLE_TT_PRIORITY
            if (depth<0 || depth>MAX_TT_DEPTH) throw std::runtime_error("invalid TT priority depth");
            if (table.size()>=size_t(capacity)) {
                while (shallowest<=MAX_TT_DEPTH && depth_fifo[shallowest].empty()) ++shallowest;
                if (shallowest>MAX_TT_DEPTH) throw std::runtime_error("empty TT priority queue");
                if (depth<shallowest) { ++priority_stats.rejected; return; }
                table.erase(depth_fifo[shallowest].front()); depth_fifo[shallowest].pop_front();
                ++priority_stats.evicted;
            }
            table.emplace(k,Entry{line,bound}); depth_fifo[depth].push_back(k);
            shallowest=std::min(shallowest,depth); ++priority_stats.admitted;
            priority_stats.max_admitted_depth=std::max(priority_stats.max_admitted_depth,int64_t(depth));
#else
            if (table.size() >= size_t(capacity)) { table.erase(fifo.front()); fifo.pop_front(); }
            table.emplace(k, Entry{line, bound}); fifo.push_back(k);
#endif
        }
#endif
    }
    void order(std::vector<Move>& ms, bool use_hint
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
               , int distance=0
#endif
               ) {
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
        (void)distance;
#endif
        Move hint{-1,-1};
        if (use_hint) {
#ifdef JUNGLE_TT_PROFILE
            TTTimer timer(tt_profile.hint_calls,tt_profile.hint_ns);
#endif
            auto it = hints.find(lookup_key(0)); if (it != hints.end()) hint = it->second;
        }
#if defined(JUNGLE_ENGINE_ALL) && (JUNGLE_ENGINE_ALL & 15)
        if(use_hint) {
            using Score=std::tuple<bool,bool,int,bool,int,int,int,int>;
            struct Ranked { Score score;Move move; };
            std::array<Ranked,MAX_MOVES> ranked;
            Move reply=counter(distance);
            ++history_stats.ordered_nodes;
            for(size_t i=0;i<ms.size();++i) {
                Move m=ms[i];bool captured=p.board[m.target]!=0;int category=captured?0:1;
                if(quiet(m)) { ++history_stats.scored_quiets;history_stats.nonzero_quiets+=history_score(m)!=0; }
#if JUNGLE_ENGINE_ALL & 8
                if(captured) { ++explore.see_calls;category=exchange_score(p,m)<0?2:0; }
#endif
                explore.counter_hits+=m==reply;
                ranked[i]={{m.target!=den(-p.side),!(m==hint),category,!(m==reply),-capture_score(m),-history_score(m)-continuation_score(m,distance),m.source,m.target},m};
            }
            std::sort(ranked.begin(),ranked.begin()+ms.size(),[](const Ranked& a,const Ranked& b){return a.score<b.score;});
            for(size_t i=0;i<ms.size();++i) ms[i]=ranked[i].move;
            return;
        }
#endif
#ifdef JUNGLE_HISTORY
        if (history_enabled && use_hint) {
            ++history_stats.ordered_nodes;
            for (Move m : ms) if (quiet(m)) {
                ++history_stats.scored_quiets;
                if (history_score(m)) ++history_stats.nonzero_quiets;
            }
            std::sort(ms.begin(), ms.end(), [&](Move a, Move b) {
                auto score = [&](Move m) { return std::make_tuple(m.target != den(-p.side), !(m == hint),
                    -std::abs(p.board[m.target]), -history_score(m), m.source, m.target); };
                return score(a) < score(b);
            });
            return;
        }
#endif
        std::sort(ms.begin(), ms.end(), [&](Move a, Move b) {
            auto score = [&](Move m) { return std::make_tuple(m.target != den(-p.side), !(m == hint), -std::abs(p.board[m.target]), m.source, m.target); };
            return score(a) < score(b);
        });
    }
    Line visit(int depth, double alpha, double beta, int distance, bool scout_window=false, int extra=0) {
        if (r.nodes >= max_nodes) { r.reason = NODE_BUDGET; throw Stop{}; }
        if (limit > 0 && seconds() >= limit) { r.reason = TIME_BUDGET; throw Stop{}; }
        if (cancel && cancel->requested.load(std::memory_order_relaxed)) { r.reason = CANCELLED; throw Stop{}; }
        ++r.nodes; r.reached = std::max(r.reached, distance);
        int table_depth=depth;
#ifdef JUNGLE_DIRECT_DEN
        if (extra<iteration_extra) ++den_stats.totals.nodes;
        if (den_extra) table_depth=3*depth+extra;
#else
        (void)extra;
#endif
#ifdef JUNGLE_ASPIRATION
        if (window_active) ++aspiration_stats.window_nodes; else ++aspiration_stats.full_window_nodes;
        if (root_research) ++aspiration_stats.research_nodes;
#endif
#ifdef JUNGLE_PVS
        if (scout_window) ++pvs_stats.scout_window_nodes; else ++pvs_stats.full_window_nodes;
        if (research_level) ++pvs_stats.research_nodes;
#else
        (void)scout_window;
#endif
        if (capacity) {
#ifdef JUNGLE_TT_PROFILE
            TTTimer timer(tt_profile.probe_calls,tt_profile.probe_ns);
#endif
            ++r.probes; auto it = table.find(lookup_key(table_depth));
            if (it != table.end()) {
                ++r.hits; const Entry& e = it->second;
#if defined(JUNGLE_ENGINE_ALL) && (JUNGLE_ENGINE_ALL & 128)
                explore.singular_candidates+=depth>=4 && e.bound==LOWER && !e.line.pv.empty() && std::abs(e.line.value)<=1. && e.line.value<beta;
#endif
                if (e.bound == EXACT || (e.bound == LOWER && e.line.value >= beta) || (e.bound == UPPER && e.line.value <= alpha)) {
                    ++r.cutoffs; return e.line;
                }
            }
        }
        auto ms = moves(p); int winner;
        if (adjudicate(p, ms, winner)) {
            Line line{winner ? (MATE - distance) * winner * p.side : 0., {}}; save(table_depth, line, EXACT); return line;
        }
        bool extend=false;
#ifdef JUNGLE_DIRECT_DEN
        if (!depth && den_extra) {
            ++den_stats.totals.checks;
            bool own=immediate_den(p,p.side), opponent=immediate_den(p,-p.side);
            if (own) ++den_stats.totals.own_threats;
            if (opponent) ++den_stats.totals.opponent_threats;
            if (own || opponent) {
                if (extra) { extend=true; ++den_stats.totals.triggers; }
                else ++den_stats.totals.limit_leaves;
            }
        }
#endif
        if (!depth && !extend) {
            ++r.evaluations; double out[3]; char err[256]{};
#ifdef JUNGLE_ACCUMULATOR
            if(jungle_terra_acc_evaluate(accumulator.get(),out,nullptr,err,sizeof(err)))
#else
            if (jungle_terra_evaluate(model, p.board.data(), S, p.side, p.ply, p.nc, p.mp, p.mn, out, nullptr, err, sizeof(err)))
#endif
                throw std::runtime_error(err);
            double value = out[0] - out[1];
            if (!std::isfinite(value) || value < -1. || value > 1.) throw std::runtime_error("invalid native utility");
            Line line{value, {}}; save(table_depth, line, EXACT); return line;
        }
#if defined(JUNGLE_ENGINE_ALL) && (JUNGLE_ENGINE_ALL & 128)
        bool pretend_futility=false,pretend_razor=false,pretend_prob=false;
        if(distance && !immediate_den(p,1) && !immediate_den(p,-1) && (!p.mp || p.mp-p.ply>8) && (!p.mn || p.mn-p.nc>8)) {
            double values[3];char error[256]{};
            if(jungle_terra_evaluate(model,p.board.data(),S,p.side,p.ply,p.nc,p.mp,p.mn,values,nullptr,error,sizeof(error))) throw std::runtime_error(error);
            ++explore.shadow_evals;double value=values[0]-values[1];
            pretend_futility=depth<=2 && std::isfinite(alpha) && value+.1*depth<=alpha;
            pretend_razor=depth<=2 && std::isfinite(alpha) && value+.25*depth<=alpha;
            pretend_prob=depth>=3 && std::isfinite(beta) && value>=beta+.15;
            explore.futility_candidates+=pretend_futility;explore.razor_candidates+=pretend_razor;explore.prob_candidates+=pretend_prob;
            explore.null_candidates+=depth>=3 && std::isfinite(beta) && value>=beta && ms.size()>1;
        }
#endif
        double alpha_in = alpha; Line best{-std::numeric_limits<double>::infinity(), {}};
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
        order(ms,ordering,distance);
#if JUNGLE_ENGINE_ALL & 1
        std::vector<Move> previous_captures;
#endif
#else
        order(ms,ordering);
#endif
#ifdef JUNGLE_HISTORY
        std::vector<Move> previous_quiets;
        int move_index = 0;
#endif
#ifdef JUNGLE_PVS
        bool first_move=true;
#endif
        for (Move m : ms) {
#ifdef JUNGLE_HISTORY
            ++move_index;
#endif
#ifdef JUNGLE_LMR_PROFILE
            auto& lmr=last_lmr_profile.by_depth[depth]; ++lmr.examined;
            bool eligible=lmr_candidate(m,depth,distance,move_index,alpha,beta);
#endif
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
            previous_move[distance]=m;previous_piece[distance]=p.board[m.source];
#endif
            Undo u = advance(m); Line child;
#ifdef JUNGLE_LMR_PROFILE
            eligible=eligible && !immediate_den(p,1) && !immediate_den(p,-1);
            LmrScope lmr_scope(lmr,r.nodes,lmr_nesting,eligible);
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
            explore.lmr_candidates+=eligible;
#endif
#endif
            try {
#ifdef JUNGLE_ACCUMULATOR
                AccStep step(accumulator.get(),p);
#endif
#ifdef JUNGLE_PVS
                auto pvs_child=[&](double a,double b,bool scout) {
#ifdef JUNGLE_DIRECT_DEN
                    return visit(std::max(0,depth-1),a,b,distance+1,scout,depth ? extra : extra-1);
#else
                    return visit(depth-1,a,b,distance+1,scout);
#endif
                };
                if (pvs_enabled && !first_move && std::isfinite(alpha)) {
                    double upper=std::min(beta,std::nextafter(alpha,std::numeric_limits<double>::infinity()));
                    if (upper>alpha) {
                        ++pvs_stats.scout_calls;
                        child=pvs_child(-upper,-alpha,true);
                        double probe=-child.value;
                        if (probe>alpha) ++pvs_stats.fail_highs; else ++pvs_stats.fail_lows;
                        if (probe>alpha && probe<beta) {
                            ++pvs_stats.researches; ResearchStep scope(research_level);
                            child=pvs_child(-beta,-alpha,scout_window);
                        }
                    } else {
                        ++pvs_stats.fallbacks;
                        child=pvs_child(-beta,-alpha,scout_window);
                    }
                } else {
                    if (pvs_enabled && !first_move) ++pvs_stats.fallbacks;
                    child=pvs_child(-beta,-alpha,scout_window);
                }
#elif defined(JUNGLE_DIRECT_DEN)
#if defined(JUNGLE_ENGINE_ALL) && (JUNGLE_ENGINE_ALL & 256)
                if(eligible) {
                    child=visit(depth-2,-beta,-alpha,distance+1,false,extra);
                    if(-child.value>alpha) { ++explore.lmr_researches;child=visit(depth-1,-beta,-alpha,distance+1,false,extra); }
                } else
#endif
                child = visit(std::max(0,depth-1),-beta,-alpha,distance+1,false,depth ? extra : extra-1);
#else
                child = visit(depth - 1, -beta, -alpha, distance + 1);
#endif
            }
            catch (...) { restore(m, u); throw; }
#ifdef JUNGLE_PVS
            first_move=false;
#endif
            restore(m, u); double value = -child.value;
#ifdef JUNGLE_LMR_PROFILE
            if(eligible) {
                ++lmr.completed;
                lmr.alpha_improvements+=value>alpha;
                lmr.beta_cutoffs+=value>=beta;
                lmr.best_changes+=value>best.value;
            }
#endif
            if (value > best.value) { best = {value, {m}}; best.pv.insert(best.pv.end(), child.pv.begin(), child.pv.end()); }
            alpha = std::max(alpha, value);
            if (alpha >= beta) {
                ++r.beta_cutoffs;
#ifdef JUNGLE_HISTORY
                ++history_stats.beta_cutoffs; history_stats.cutoff_index_sum += move_index;
                if (move_index == 1) ++history_stats.first_move_cutoffs;
                if (history_enabled && depth>0 && quiet(m)) {
                    int bonus = std::min(2048, 32*depth*depth);
                    update_history(m, bonus);
                    for (Move failed : previous_quiets) update_history(failed, -bonus);
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
                    continuation_reward(m,distance,bonus);
                    for(Move failed:previous_quiets) continuation_reward(failed,distance,-bonus);
#endif
                }
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
#if JUNGLE_ENGINE_ALL & 1
                if(depth>0 && p.board[m.target]) { int bonus=std::min(2048,32*depth*depth);capture_reward(m,bonus);for(Move failed:previous_captures) capture_reward(failed,-bonus); }
#endif
#if JUNGLE_ENGINE_ALL & 4
                if(distance && depth>0) { counter_move[p.side>0?0:1][std::abs(previous_piece[distance-1])-1][previous_move[distance-1].target]=m;++explore.counter_updates; }
#endif
#endif
#endif
                break;
            }
#ifdef JUNGLE_HISTORY
            if (history_enabled && quiet(m)) previous_quiets.push_back(m);
#if defined(JUNGLE_ENGINE_ALL) && (JUNGLE_ENGINE_ALL & 1)
            if(p.board[m.target]) previous_captures.push_back(m);
#endif
#endif
        }
        Bound bound = best.value <= alpha_in ? UPPER : best.value >= beta ? LOWER : EXACT;
#if defined(JUNGLE_ENGINE_ALL) && (JUNGLE_ENGINE_ALL & 128)
        explore.futility_unsafe+=pretend_futility && best.value>alpha_in;
        explore.razor_unsafe+=pretend_razor && best.value>alpha_in;
        explore.prob_unsafe+=pretend_prob && best.value<beta;
#endif
        save(table_depth, best, bound); return best;
    }
public:
    Search(void* m, const Position& position, int md, int64_t mnodes, double tl, int cap, bool ord, bool loss, Cancel* token, Result& out, bool history_mode=false, bool pvs_mode=false, bool aspiration_mode=false, int den_mode=0)
        : model(m), p(position), original(position), max_depth(md), capacity(cap), max_nodes(mnodes), limit(tl),
          ordering(ord), forced_loss(loss), cancel(token), start(Clock::now()), r(out) {
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
        last_explore_stats={};
#endif
#ifdef JUNGLE_TT_PRIORITY
        last_priority_stats={};
#endif
#ifdef JUNGLE_TT_HASH
        position_hash=board_hash(p);
#endif
#ifdef JUNGLE_TT_COMPACT
        for (int sq=0;sq<S;++sq) packed_board[sq]=int8_t(p.board[sq]);
#endif
#ifdef JUNGLE_DIRECT_DEN
        den_extra=den_mode; last_den_stats={}; den_stats.enabled=den_mode!=0; den_stats.extra=den_mode;
#ifdef JUNGLE_LMR_PROFILE
        last_lmr_profile={};
#endif
#else
        (void)den_mode;
#endif
#ifdef JUNGLE_TT_PROFILE
        tt_profile={}; tt_profile.key_bytes=sizeof(Key);
#endif
#ifdef JUNGLE_ASPIRATION
        aspiration_enabled=aspiration_mode; last_aspiration_stats={}; aspiration_stats.enabled=aspiration_enabled;
#else
        (void)aspiration_mode;
#endif
#ifdef JUNGLE_PVS
        pvs_enabled=pvs_mode; last_pvs_stats={}; pvs_stats.enabled=pvs_enabled;
#else
        (void)pvs_mode;
#endif
#ifdef JUNGLE_HISTORY
        history_enabled = history_mode && ordering; last_history_stats = {};
        history_stats.enabled = history_enabled;
#else
        (void)history_mode;
#endif
#ifdef JUNGLE_ACCUMULATOR
        last_acc_stats={}; char err[256]{};
        accumulator.reset(jungle_terra_acc_create(m,p.board.data(),S,p.side,p.ply,p.nc,p.mp,p.mn,65,err,sizeof(err)));
        if(!accumulator) throw std::runtime_error(err);
#endif
    }
    void run() {
        r = {}; auto ms = moves(p); int winner;
        if (adjudicate(p, ms, winner)) {
            r.reason = TERMINAL; r.nodes = 1; r.value = MATE * winner * p.side;
#ifdef JUNGLE_ASPIRATION
            aspiration_stats.full_window_nodes=1;
#endif
#ifdef JUNGLE_PVS
            pvs_stats.full_window_nodes=1;
#endif
        } else {
            order(ms, false); r.length = 1; r.pv[0] = ms[0]; r.value = std::numeric_limits<double>::quiet_NaN();
            for (int depth = 1; depth <= max_depth; ++depth) {
                int64_t before_nodes = r.nodes, before_evaluations = r.evaluations; double before_time = seconds(); Line line;
#ifdef JUNGLE_DIRECT_DEN
                iteration_extra=std::min(den_extra,MAX_DEPTH-depth);
                auto before_den=den_stats.totals;
#endif
                try {
#if defined(JUNGLE_DIRECT_DEN) && defined(JUNGLE_ASPIRATION)
                    line=root(depth);
#elif defined(JUNGLE_DIRECT_DEN)
                    line=visit(depth,-std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity(),0,false,iteration_extra);
#elif defined(JUNGLE_ASPIRATION)
                    line=root(depth);
#else
                    line = visit(depth, -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), 0);
#endif
                }
                catch (const Stop&) { break; }
                r.depth = depth; r.value = line.value; r.length = int(line.pv.size());
                std::copy(line.pv.begin(), line.pv.end(), r.pv);
                auto& it = r.iteration[r.iterations++]; it.depth = depth; it.value = line.value; it.length = r.length;
                std::copy(line.pv.begin(), line.pv.end(), it.pv); it.nodes = r.nodes - before_nodes;
                it.evaluations = r.evaluations - before_evaluations; it.cumulative_nodes = r.nodes;
                it.seconds = seconds() - before_time; it.cumulative_seconds = seconds();
                int proof_depth=depth;
#ifdef JUNGLE_DIRECT_DEN
                den_stats.iterations[depth-1]=difference(den_stats.totals,before_den);
                proof_depth+=iteration_extra;
#endif
#if !defined(JUNGLE_ENGINE_ALL) || !(JUNGLE_ENGINE_ALL & 256)
                if (line.value >= MATE - proof_depth) { r.reason = PROVEN_WIN; break; }
                if (forced_loss && line.value <= -MATE + proof_depth) { r.reason = PROVEN_LOSS; break; }
#else
                (void)proof_depth;
#endif
#ifdef JUNGLE_TIME_PREDICT
                // Frozen offline calibration. Only complete and stable iterations can stop early.
                if(limit>0 && depth>=3 && depth<max_depth && it.pv[0]==r.iteration[depth-2].pv[0]
                   && it.seconds*3.1626194702490724>.75*std::max(0.,limit-it.cumulative_seconds)) {
                    r.reason=static_cast<Reason>(7);break;
                }
#endif
            }
        }
        r.restored = p == original; if (!r.restored) throw std::runtime_error("native root not restored");
#ifdef JUNGLE_TT_HASH_DEBUG
        if (position_hash != board_hash(original)) throw std::runtime_error("TT root hash not restored");
#ifdef JUNGLE_TT_COMPACT
        for (int sq=0;sq<S;++sq) if (packed_board[sq]!=original.board[sq])
            throw std::runtime_error("compact TT root not restored");
#endif
#endif
#ifdef JUNGLE_ACCUMULATOR
        char err[256]{};
        if(jungle_terra_acc_stats(accumulator.get(),&last_acc_stats,err,sizeof(err))) throw std::runtime_error(err);
        if(!last_acc_stats.restored || last_acc_stats.pushes!=last_acc_stats.pops) throw std::runtime_error("accumulator root not restored");
#endif
#ifdef JUNGLE_DIRECT_DEN
        last_den_stats=den_stats;
#endif
        r.entries = int64_t(table.size()); r.hints = int64_t(hints.size()); r.seconds = seconds();
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
        last_explore_stats=explore;
#endif
#ifdef JUNGLE_TT_PRIORITY
        for (const auto& queue : depth_fifo) priority_stats.queued+=int64_t(queue.size());
        if (priority_stats.queued!=r.entries || priority_stats.admitted-priority_stats.evicted!=r.entries)
            throw std::runtime_error("TT priority queues differ");
        last_priority_stats=priority_stats;
#endif
#ifdef JUNGLE_HISTORY
        last_history_stats = history_stats;
#endif
#ifdef JUNGLE_PVS
        if (research_level) throw std::runtime_error("PVS research scope not restored");
        last_pvs_stats=pvs_stats;
#endif
#ifdef JUNGLE_ASPIRATION
        last_aspiration_stats=aspiration_stats;
#endif
    }
};
void inspect(const Position& p, StateResult& out) {
    out = {}; out.position = p; auto ms = moves(p); out.count = int(ms.size());
    if (out.count > MAX_MOVES) throw std::runtime_error("native move buffer overflow");
    std::copy(ms.begin(), ms.end(), out.moves); out.verdict = adjudicate(p, ms, out.winner);
}
uint64_t paths(Position& p, int depth) {
    auto ms = moves(p); int winner;
    if (!depth || adjudicate(p, ms, winner)) return 1;
    uint64_t total = 0;
    for (Move m : ms) {
        Undo u = push(p, m); uint64_t n;
        try { n = paths(p, depth - 1); } catch (...) { pop(p, m, u); throw; }
        pop(p, m, u);
        if (std::numeric_limits<uint64_t>::max() - total < n) throw std::runtime_error("native path count overflow");
        total += n;
    }
    return total;
}
} // namespace
extern "C" {
#if defined(JUNGLE_ENGINE_ALL) && JUNGLE_ENGINE_ALL
const char* jungle_engine_explore_abi() { return "jungle-engine-independent-explore-f64-v1"; }
int jungle_engine_explore_flags() { return JUNGLE_ENGINE_ALL; }
size_t jungle_engine_explore_stats_size() { return sizeof(ExploreStats); }
int jungle_engine_explore_stats(ExploreStats* out) { if(!out) return 1;*out=last_explore_stats;return 0; }
#ifdef JUNGLE_LMR_PROFILE
size_t jungle_engine_explore_lmr_size() { return sizeof(JungleLmrProfile); }
int jungle_engine_explore_lmr_last(JungleLmrProfile* out) { if(!out) return 1;*out=last_lmr_profile;return 0; }
#endif
int jungle_engine_explore_see(const Position* pos,const Move* move,int* out) {
    try { if(!pos || !move || !out) return 1;validate(*pos);auto legal=moves(*pos);if(std::find(legal.begin(),legal.end(),*move)==legal.end()) return 1;*out=exchange_score(*pos,*move);return 0; } catch(...) { return 1; }
}
#endif
#ifdef JUNGLE_TT_HASH
const char* jungle_search_tt_hash_abi() { return "jungle-tt-hash-zobrist-full-key-f64-v1"; }
#ifdef JUNGLE_TIME_PREDICT
const char* jungle_time_predict_abi() { return "jungle-stable-complete-time-predict-v1"; }
#endif
#endif
#ifdef JUNGLE_TT_SAVE
const char* jungle_search_tt_save_abi() { return "jungle-tt-save-try-emplace-fifo-f64-v1"; }
#endif
#ifdef JUNGLE_TT_PRIORITY
const char* jungle_search_tt_priority_abi() { return "jungle-tt-priority-depth-fifo-f64-v1"; }
size_t jungle_search_tt_priority_stats_size() { return sizeof(PriorityStats); }
int jungle_search_tt_priority_last(PriorityStats* out) { if(!out) return 1; *out=last_priority_stats; return 0; }
#endif
#ifdef JUNGLE_TT_COMPACT
const char* jungle_search_tt_compact_abi() { return "jungle-tt-full-key-i8-board-f64-v1"; }
size_t jungle_search_tt_compact_key_size() { return sizeof(Key); }
#endif
#ifdef JUNGLE_TT_PROFILE
const char* jungle_search_tt_profile_abi() { return "jungle-tt-profile-ns-v1"; }
size_t jungle_search_tt_profile_size() { return sizeof(JungleTTProfile); }
int jungle_search_tt_profile_last(JungleTTProfile* out) { if(!out) return 1; *out=tt_profile; return 0; }
#endif
const char* jungle_search_abi() {
#ifdef JUNGLE_DIRECT_DEN
    return "jungle-search-native-acc-history-direct-den-f64-v1";
#elif defined(JUNGLE_ASPIRATION)
    return "jungle-search-native-acc-history-aspiration-f64-v1";
#elif defined(JUNGLE_PVS)
    return "jungle-search-native-acc-history-pvs-f64-v1";
#elif defined(JUNGLE_HISTORY)
    return "jungle-search-native-acc-history-f64-v1";
#elif defined(JUNGLE_ACCUMULATOR)
    return "jungle-search-native-acc-exact-f64-v1";
#else
    return "jungle-search-native-f64-v1";
#endif
}
#ifdef JUNGLE_DIRECT_DEN
const char* jungle_search_direct_den_abi() { return "jungle-direct-den-two-ply-v1"; }
size_t jungle_search_direct_den_stats_size() { return sizeof(JungleDenStats); }
int jungle_search_direct_den_last_stats(JungleDenStats* out) { if(!out) return 1; *out=last_den_stats; return 0; }
#endif
#ifdef JUNGLE_ASPIRATION
const char* jungle_search_aspiration_abi() { return "jungle-aspiration-root-f64-v1"; }
size_t jungle_search_aspiration_stats_size() { return sizeof(JungleAspirationStats); }
int jungle_search_aspiration_last_stats(JungleAspirationStats* out) { if(!out) return 1; *out=last_aspiration_stats; return 0; }
#endif
#ifdef JUNGLE_PVS
const char* jungle_search_pvs_abi() { return "jungle-pvs-nextafter-f64-v1"; }
size_t jungle_search_pvs_stats_size() { return sizeof(JunglePvsStats); }
int jungle_search_pvs_last_stats(JunglePvsStats* out) { if(!out) return 1; *out=last_pvs_stats; return 0; }
#endif
#ifdef JUNGLE_HISTORY
const char* jungle_search_history_abi() { return "jungle-history-quiet-piece-to-v1"; }
size_t jungle_search_history_stats_size() { return sizeof(JungleHistoryStats); }
int jungle_search_history_last_stats(JungleHistoryStats* out) { if(!out) return 1; *out=last_history_stats; return 0; }
#endif
#ifdef JUNGLE_ACCUMULATOR
int jungle_search_acc_last_stats(JungleAccStats* out) { if(!out) return 1; *out=last_acc_stats; return 0; }
#endif
size_t jungle_search_position_size() { return sizeof(Position); }
size_t jungle_search_state_size() { return sizeof(StateResult); }
size_t jungle_search_result_size() { return sizeof(Result); }
void* jungle_search_cancel_create() { try { return new Cancel; } catch (...) { return nullptr; } }
void jungle_search_cancel_set(void* token) { if (token) static_cast<Cancel*>(token)->requested.store(true, std::memory_order_relaxed); }
void jungle_search_cancel_destroy(void* token) { delete static_cast<Cancel*>(token); }
int jungle_search_state(const Position* p, const Move* sequence, int count, StateResult* out, int* restored, char* err, size_t size) {
    try {
        if (!p || !out || !restored || count < 0 || count > 400 || (count && !sequence)) throw std::runtime_error("invalid state request");
        validate(*p); Position work = *p; std::vector<Undo> undo; undo.reserve(size_t(count));
        for (int i = 0; i < count; ++i) {
            auto ms = moves(work);
            if (std::find(ms.begin(), ms.end(), sequence[i]) == ms.end()) throw std::runtime_error("illegal native move");
            undo.push_back(push(work, sequence[i]));
        }
        inspect(work, *out);
        for (int i = count - 1; i >= 0; --i) pop(work, sequence[i], undo[size_t(i)]);
        *restored = work == *p; if (!*restored) throw std::runtime_error("native state not restored"); return 0;
    } catch (const std::exception& e) { fail(err, size, e.what()); return 1; }
}
int jungle_search_paths(const Position* p, int depth, uint64_t* out, char* err, size_t size) {
    try {
        if (!p || !out || depth < 0 || depth > 4) throw std::runtime_error("invalid path request");
        validate(*p); Position work = *p; *out = paths(work, depth);
        if (!(work == *p)) throw std::runtime_error("native paths not restored");
        return 0;
    } catch (const std::exception& e) { fail(err, size, e.what()); return 1; }
}
int jungle_search_run(void* model, const Position* p, int depth, int64_t nodes, double limit, int capacity,
                      int ordering, int forced_loss, void* token, Result* out, char* err, size_t size) {
    try {
        if (!model || !p || !out || depth < 1 || depth > MAX_DEPTH || nodes < 1 || !std::isfinite(limit) || limit < 0
            || capacity < 0 || capacity > 500000 || (ordering != 0 && ordering != 1) || (forced_loss != 0 && forced_loss != 1))
            throw std::runtime_error("invalid native search request");
        validate(*p); Search search(model, *p, depth, nodes, limit, capacity, bool(ordering), bool(forced_loss), static_cast<Cancel*>(token), *out
#ifdef JUNGLE_DIRECT_DEN
            , true,
#ifdef JUNGLE_PVS
            true,
#else
            false,
#endif
#ifdef JUNGLE_ASPIRATION
            true,
#else
            false,
#endif
            2
#elif defined(JUNGLE_ASPIRATION)
            , true, false, true
#elif defined(JUNGLE_PVS)
            , true, true
#elif defined(JUNGLE_HISTORY)
            , true
#endif
        );
        search.run(); return 0;
    } catch (const std::exception& e) { fail(err, size, e.what()); return 1; }
}
#ifdef JUNGLE_HISTORY
int jungle_search_history_plain_run(void* model, const Position* p, int depth, int64_t nodes, double limit, int capacity,
                      int ordering, int forced_loss, void* token, Result* out, char* err, size_t size) {
    try {
        if (!model || !p || !out || depth < 1 || depth > MAX_DEPTH || nodes < 1 || !std::isfinite(limit) || limit < 0
            || capacity < 0 || capacity > 500000 || (ordering != 0 && ordering != 1) || (forced_loss != 0 && forced_loss != 1))
            throw std::runtime_error("invalid native search request");
        validate(*p); Search search(model, *p, depth, nodes, limit, capacity, bool(ordering), bool(forced_loss), static_cast<Cancel*>(token), *out, false);
        search.run(); return 0;
    } catch (const std::exception& e) { fail(err, size, e.what()); return 1; }
}
#endif
#ifdef JUNGLE_PVS
int jungle_search_pvs_plain_run(void* model, const Position* p, int depth, int64_t nodes, double limit, int capacity,
                      int ordering, int forced_loss, void* token, Result* out, char* err, size_t size) {
    try {
        if (!model || !p || !out || depth < 1 || depth > MAX_DEPTH || nodes < 1 || !std::isfinite(limit) || limit < 0
            || capacity < 0 || capacity > 500000 || (ordering != 0 && ordering != 1) || (forced_loss != 0 && forced_loss != 1))
            throw std::runtime_error("invalid native search request");
        validate(*p); Search search(model,*p,depth,nodes,limit,capacity,bool(ordering),bool(forced_loss),static_cast<Cancel*>(token),*out,true,false);
        search.run(); return 0;
    } catch (const std::exception& e) { fail(err,size,e.what()); return 1; }
}
#endif
#ifdef JUNGLE_ASPIRATION
int jungle_search_aspiration_plain_run(void* model, const Position* p, int depth, int64_t nodes, double limit, int capacity,
                      int ordering, int forced_loss, void* token, Result* out, char* err, size_t size) {
    try {
        if (!model || !p || !out || depth < 1 || depth > MAX_DEPTH || nodes < 1 || !std::isfinite(limit) || limit < 0
            || capacity < 0 || capacity > 500000 || (ordering != 0 && ordering != 1) || (forced_loss != 0 && forced_loss != 1))
            throw std::runtime_error("invalid native search request");
        validate(*p); Search search(model,*p,depth,nodes,limit,capacity,bool(ordering),bool(forced_loss),static_cast<Cancel*>(token),*out,true,false,false);
        search.run(); return 0;
    } catch (const std::exception& e) { fail(err,size,e.what()); return 1; }
}
#endif
#ifdef JUNGLE_DIRECT_DEN
int jungle_search_direct_den_plain_run(void* model, const Position* p, int depth, int64_t nodes, double limit, int capacity,
                      int ordering, int forced_loss, void* token, Result* out, char* err, size_t size) {
    try {
        if (!model || !p || !out || depth < 1 || depth > MAX_DEPTH || nodes < 1 || !std::isfinite(limit) || limit < 0
            || capacity < 0 || capacity > 500000 || (ordering != 0 && ordering != 1) || (forced_loss != 0 && forced_loss != 1))
            throw std::runtime_error("invalid native search request");
        validate(*p); Search search(model,*p,depth,nodes,limit,capacity,bool(ordering),bool(forced_loss),static_cast<Cancel*>(token),*out,true,false,false,0);
        search.run(); return 0;
    } catch (const std::exception& e) { fail(err,size,e.what()); return 1; }
}
#endif

}
