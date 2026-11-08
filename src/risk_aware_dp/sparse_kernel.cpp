// Existing coordinate forecasts use the same arithmetic layout and DP as the
// streamed backend. No dense time-grid lookup or second recurrence is needed.
#include "compact_kernel.cpp"
#include <chrono>
#include <queue>

extern "C" int sparse_plan(const int32_t* m, const int32_t* xy,
                           const uint8_t* allowed, int32_t* output,
                           int64_t* stats, double* timing) {
    try {
        using clock = std::chrono::steady_clock;
        const auto began = clock::now();
        const int n=m[0], humans=m[1], frames=m[2], width=m[3], height=m[4];
        const int horizon=m[5], source=m[6], target=m[7], cells=width*height;
        const int dx[4]={0,0,-1,1}, dy[4]={-1,1,0,0};
        auto bfs = [&](int root) {
            std::vector<int32_t> distance(cells,-1);
            std::queue<int> pending;
            distance[root]=0; pending.push(root);
            while (!pending.empty()) {
                const int u=pending.front(); pending.pop();
                for (int a=0; a<4; ++a) {
                    int x=u%width+dx[a], y=u/width+dy[a];
                    if (x<0 || y<0 || x>=width || y>=height) continue;
                    const int v=y*width+x;
                    if (allowed[v] && distance[v]<0) {
                        distance[v]=distance[u]+1;
                        pending.push(v);
                    }
                }
            }
            return distance;
        };
        const auto ds=bfs(source), dg=bfs(target);
        if (ds[target]<0 || ds[target]>horizon) return 1;
        std::vector<int64_t> offsets(static_cast<size_t>(cells)+1,0);
        for (int v=0; v<cells; ++v) {
            int64_t count=0;
            if (ds[v]>=0 && dg[v]>=0 &&
                    int64_t(ds[v])+dg[v]<=horizon)
                count=(horizon-ds[v]-dg[v])/2+1;
            offsets[v+1]=offsets[v]+count;
        }
        const int64_t nodes=offsets[cells];
        std::vector<int64_t> vertex(nodes,0), edge(nodes*4,0);
        const auto prepared=clock::now();
        for (int s=0; s<n; ++s) for (int j=0; j<humans; ++j) {
            const int64_t base=(int64_t(s)*humans+j)*frames*2;
            int previous=xy[base+1]*width+xy[base];
            for (int t=1; t<=horizon; ++t) {
                const int after=xy[base+2LL*t+1]*width+xy[base+2LL*t];
                compact_add_transition(t, previous, after, width, horizon, 2,
                    ds.data(), dg.data(), offsets.data(), vertex.data(), edge.data());
                previous=after;
            }
        }
        const auto counted=clock::now();
        const int status=compact_plan(width,height,horizon,source,target,2,
            ds.data(),dg.data(),offsets.data(),vertex.data(),edge.data(),output,stats);
        if (status) return status;
        stats[2]=nodes;
        timing[0]=std::chrono::duration<double>(prepared-began).count();
        timing[1]=std::chrono::duration<double>(counted-prepared).count();
        timing[2]=std::chrono::duration<double>(clock::now()-counted).count();
        return 0;
    } catch (const std::exception&) {
        return 3;
    }
}
