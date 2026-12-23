    void update(AccView& out,const AccView* parent,int64_t* view) {
        if(!model.delta) { ++counts.full_mode; ++view[4]; }
        else if(!parent) { ++counts.no_parent; ++view[5]; }
        else if(out.mirrored!=parent->mirrored) { ++counts.mirror_refreshes; ++view[6]; }
        else {
            std::array<int,ACTIVE> removed,added;
            int nr=0,na=0;
            size_t a=0,b=0;
            auto& before=parent->ids;
            auto& after=out.ids;
            while(a<before.size() || b<after.size()) {
                if(b==after.size() || (a<before.size() && before[a]<after[b])) removed[nr++]=before[a++];
                else if(a==before.size() || before[a]>after[b]) added[na++]=after[b++];
                else { ++a; ++b; }
            }
            if(size_t(nr+na)<after.size()) {
                out.raw=parent->raw;
                counts.copy_bytes+=sizeof(out.raw);
                add_rows(out.raw,model.codes.data(),removed.data(),nr,true);
                add_rows(out.raw,model.codes.data(),added.data(),na,false);
                ++counts.delta_views; ++view[1]; view[3]+=nr+na;
                counts.delta_rows+=nr+na;
                return;
            }
            ++counts.cost_refreshes; ++view[7];
        }
        out.raw.fill(0);
        add_rows(out.raw,model.codes.data(),out.ids.data(),int(out.ids.size()),false);
        ++counts.full_views; ++view[0]; view[2]+=int64_t(out.ids.size());
        counts.full_rows+=int64_t(out.ids.size());
    }
    void ensure(size_t depth) {
        auto& frame=frames[depth];
        if(frame.ready) return;
        const auto& board=frame.position.board;
        for(int v=0;v<2;++v) {
            auto& out=frame.views[v];
#ifdef JQ_DIAGNOSTIC
            auto t=std::chrono::steady_clock::now();
#endif
            out.ids=features(model,v ? opposite(board) : board,out.mirrored);
#ifdef JQ_DIAGNOSTIC
            counts.feature_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-t).count();
            jq::check(out.ids);
#endif
            ++counts.feature_extractions;
            const auto* parent=depth && frames[depth-1].ready ? &frames[depth-1].views[v] : nullptr;
            update(out,parent,counts.by_view[v]);
        }
        frame.ready=true; ++counts.frames_ready;
    }
public:
#ifdef JQ_DIAGNOSTIC
    void raw(int32_t* out) {
        ensure(frames.size()-1);
        const auto& f=frames.back();
        for(int v=0;v<2;++v) {
            const auto& x=f.views[f.position.side>0?v:1-v].raw;
            std::copy(x.begin(),x.end(),out+v*H);
        }
    }
#endif

