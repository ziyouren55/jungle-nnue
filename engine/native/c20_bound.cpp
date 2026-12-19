// Offline only. Reuse the native legal generator, with no evaluator calls or TT.
#include "search_f64.cpp"

namespace {
struct Proof {
    int side, goal, remaining, used=0;
    // Goal 0: win. 1: win by den. 2: terminate with win or draw.
    int solve(Position& p, int depth, int* line) {
        if (remaining<=0) return -1;
        --remaining;
        ++used;
        auto ms=moves(p);
        int winner=0;
        int reason=adjudicate(p,ms,winner);
        line[0]=-1;
        if (reason) {
            line[1]=reason;
            return (winner==side && (goal!=1 || reason==DEN)) || (goal==2 && winner==0);
        }
        if (!depth) return 0;
        auto score=[&](Move m) {
            return 100*(m.target==den(-p.side))+20*trap(m.target,-p.side)
                +10*(p.board[m.target]!=0)+5*trap(m.target,p.side);
        };
        std::stable_sort(ms.begin(),ms.end(),[&](Move a,Move b){return score(a)>score(b);});
        const int decisive=p.side==side;
        for (auto m:ms) {
            auto u=push(p,m);
            int value=solve(p,depth-1,line+2);
            pop(p,m,u);
            if (value<0) return -1;
            line[0]=m.source;
            line[1]=m.target;
            if (value==decisive) return value;
        }
        return 1-decisive;
    }
};
}

extern "C" int c20_bound(Position* p,int depth,int side,int goal,int limit,int* line,int* nodes) {
    if (depth<0 || depth>6 || goal<0 || goal>2) return -1;
    Proof proof{side,goal,limit};
    auto value=proof.solve(*p,depth,line);
    *nodes=proof.used;
    return value;
}
