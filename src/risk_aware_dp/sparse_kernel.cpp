// Exact expected-event DP, pruning unreachable and deadline-infeasible nodes.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <queue>
#include <vector>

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
        std::vector<int> distance(cells,-1);
        std::queue<int> pending;
        distance[root]=0; pending.push(root);
        while (!pending.empty()) {
            int u=pending.front(); pending.pop();
            for (int a=0;a<4;++a) {
                int x=u%width+dx[a], y=u/width+dy[a];
                if (x<0 || y<0 || x>=width || y>=height) continue;
                int v=y*width+x;
                if (allowed[v] && distance[v]<0) {
                    distance[v]=distance[u]+1; pending.push(v);
                }
            }
        }
        return distance;
    };
    const auto ds=bfs(source), dg=bfs(target);
    if (ds[target]<0 || ds[target]>horizon) return 1;
    std::vector<int> lookup(static_cast<size_t>(horizon+1)*cells,-1);
    std::vector<int> node_cell, node_time;
    for (int t=0;t<=horizon;++t) for (int v=0;v<cells;++v) {
        if (allowed[v] && ds[v]>=0 && ds[v]<=t && dg[v]>=0 &&
            t+dg[v]<=horizon && (t-ds[v])%2==0) {
            lookup[static_cast<size_t>(t)*cells+v]=node_cell.size();
            node_cell.push_back(v); node_time.push_back(t);
        }
    }
    const size_t nodes=node_cell.size();
    std::vector<int64_t> vertex(nodes,0), edge(nodes*4,0);
    const auto prepared=clock::now();
    for (int s=0;s<n;++s) for (int j=0;j<humans;++j) {
        const size_t base=(static_cast<size_t>(s)*humans+j)*frames*2;
        int previous=xy[base+1]*width+xy[base];
        for (int t=1;t<=horizon;++t) {
            int x=xy[base+2*t], y=xy[base+2*t+1], after=y*width+x;
            int vstate=lookup[static_cast<size_t>(t)*cells+after];
            if (vstate>=0) ++vertex[vstate];
            int delta_x=previous%width-x, delta_y=previous/width-y;
            if (std::abs(delta_x)+std::abs(delta_y)==1) {
                int estate=lookup[static_cast<size_t>(t)*cells+previous];
                if (estate>=0) {
                    int action=delta_y==-1?0:delta_y==1?1:delta_x==-1?2:3;
                    ++edge[static_cast<size_t>(estate)*4+action];
                }
            }
            previous=after;
        }
    }
    const auto counted=clock::now();
    const int64_t infinity=std::numeric_limits<int64_t>::max()/4;
    std::vector<int64_t> cost(nodes,infinity);
    std::vector<int> parents(nodes,-1);
    int initial=lookup[source];
    cost[initial]=0;
    int best_node=-1;
    int64_t best_cost=infinity;
    for (size_t node=0;node<nodes;++node) {
        int v=node_cell[node], t=node_time[node];
        if (t==0) continue;
        for (int a=0;a<4;++a) {
            int x=v%width-dx[a], y=v/width-dy[a];
            if (x<0 || y<0 || x>=width || y>=height) continue;
            int u=y*width+x;
            if (u==target) continue; // The goal is terminal.
            int pred=lookup[static_cast<size_t>(t-1)*cells+u];
            if (pred<0 || cost[pred]>=infinity) continue;
            int64_t value=cost[pred]+vertex[node]+edge[node*4+a];
            if (value<cost[node]) { cost[node]=value; parents[node]=pred; }
        }
        if (v==target && cost[node]<best_cost) {
            best_cost=cost[node]; best_node=node;
        }
    }
    if (best_node<0) return 1;
    int steps=node_time[best_node], node=best_node;
    for (int t=steps;t>=0;--t) {
        output[t]=node_cell[node];
        if (t) node=parents[node];
        if (node<0) return 2;
    }
    stats[0]=steps; stats[1]=best_cost; stats[2]=nodes;
    timing[0]=std::chrono::duration<double>(prepared-began).count();
    timing[1]=std::chrono::duration<double>(counted-prepared).count();
    timing[2]=std::chrono::duration<double>(clock::now()-counted).count();
    return 0;
    } catch (const std::exception&) {
        return 3;
    }
}
