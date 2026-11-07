// Source-equivalent coupled tabular MDP and human simulation.
// The historical reward accumulation, reordered-human swap-index bug, hidden
// back-point/order carryover and exact NumPy/Python RNG streams are retained.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <numpy/random/bitgen.h>

struct PythonMT19937 {
    uint32_t words[624]; int index;
    explicit PythonMT19937(const uint32_t* s):index(int(s[624])) { std::copy(s,s+624,words); }
    uint32_t next_u32() {
        if(index>=624) {
            for(int i=0;i<624;++i) {
                uint32_t y=(words[i]&0x80000000U)|(words[(i+1)%624]&0x7fffffffU);
                words[i]=words[(i+397)%624]^(y>>1)^((y&1U)?0x9908b0dfU:0U);
            }
            index=0;
        }
        uint32_t y=words[index++]; y^=y>>11; y^=(y<<7)&0x9d2c5680U;
        y^=(y<<15)&0xefc60000U; y^=y>>18; return y;
    }
    double random() {
        uint32_t a=next_u32()>>5,b=next_u32()>>6;
        return (double(a)*67108864.0+double(b))*(1.0/9007199254740992.0);
    }
    void save(uint32_t* s) {std::copy(words,words+624,s);s[624]=uint32_t(index);}
};

static uint32_t interval32(bitgen_t* rng,uint32_t maximum) {
    if(maximum==0)return 0;
    uint32_t mask=maximum;mask|=mask>>1;mask|=mask>>2;mask|=mask>>4;mask|=mask>>8;mask|=mask>>16;
    uint32_t value;
    do {value=rng->next_uint32(rng->state)&mask;}while(value>maximum);
    return value;
}

extern "C" int mdp_learning_literal(
    int cells,int width,int humans,int episodes,int robot_start,int robot_goal,
    const int32_t* transitions,const int32_t* neighbors,const int32_t* degrees,
    const int32_t* human_starts,const int32_t* goals,const double* factors,
    const int32_t* initial_back,const int32_t* initial_order,
    double alpha,double gamma,double epsilon,bitgen_t* numpy_rng,uint32_t* python_state,
    double* q,double* rewards,int32_t* visited_order,int32_t* visited_count,
    int32_t* final_states,int32_t* final_back,int32_t* final_order,int32_t* final_degrees,
    int32_t* cache_order,int32_t* cache_count,int32_t** final_paths,int64_t* path_lengths,
    int64_t* total_steps,int64_t* conflict_count) {
    if(python_state[624]>624)return -3;
    PythonMT19937 py_rng(python_state);
    std::vector<int32_t> state(humans),back(initial_back,initial_back+humans),order(initial_order,initial_order+humans);
    std::vector<int32_t> old_rank_states(humans),degree_now(humans);
    std::vector<int32_t> previous_states(humans),touched;
    std::vector<std::vector<int32_t>> paths(humans);
    std::vector<unsigned char> cached(int64_t(humans)*cells);
    std::vector<int> counts(cells+1);
    std::vector<unsigned char> occupied(cells+1),seen(cells);
    int created=0;int64_t steps=0,conflicts=0;
    auto touch=[&](int s){if(!seen[s]){seen[s]=1;visited_order[created++]=s;}};
    for(int episode=0;episode<episodes;++episode) {
        std::copy(human_starts,human_starts+humans,state.begin());
        // reset() discards every earlier episode's paths. Only the last
        // episode contributes to the simulator continuation state.
        const bool keep_paths=(episode==episodes-1);
        if(keep_paths)for(int h=0;h<humans;++h){paths[h].clear();paths[h].push_back(state[h]);}
        bool settled=false;
        int settled_conflicts=0;
        int robot=robot_start; double reward_sum=0.0;
        while(robot!=robot_goal) {
            touch(robot);
            int legal[4],number=0;
            for(int a=0;a<4;++a)if(transitions[robot*4+a]>=0)legal[number++]=a;
            if(number==0)return -4;
            int candidates[4],n_candidates=0;
            if(numpy_rng->next_double(numpy_rng->state)<epsilon) {
                for(int i=0;i<number;++i)candidates[n_candidates++]=legal[i];
            } else {
                double maximum=q[robot*4+legal[0]];
                for(int i=1;i<number;++i)if(q[robot*4+legal[i]]>maximum)maximum=q[robot*4+legal[i]];
                // Historical MDP uses exact equality, unlike released MPRL's isclose.
                for(int i=0;i<number;++i)if(q[robot*4+legal[i]]==maximum)candidates[n_candidates++]=legal[i];
            }
            int action=candidates[interval32(numpy_rng,n_candidates-1)];
            int next=transitions[robot*4+action];
            double reward=(next==robot_goal)?10.0:-0.1;
            for(int rank=0;rank<humans;++rank)old_rank_states[rank]=state[order[rank]];
            if(!settled) {
                // Once all humans have reached their goals, the source keeps
                // reading the same neighbors and applying the same stable sort.
                // Perform that first settled step, then reuse its fixed state.
                bool all_at_goal=true;
                for(int h=0;h<humans;++h)if(state[h]!=goals[h]){all_at_goal=false;break;}
                for(int c:touched){counts[c]=0;occupied[c]=false;}
                touched.clear();
                for(int rank=0;rank<humans;++rank) {
                    int h=order[rank];
                    if(!cached[int64_t(h)*cells+state[h]]) {
                        cached[int64_t(h)*cells+state[h]]=1;
                        cache_order[int64_t(h)*cells+cache_count[h]++]=state[h];
                    }
                    degree_now[h]=degrees[state[h]];
                    final_degrees[h]=degree_now[h];
                    for(int a=0;a<5;++a){int c=neighbors[state[h]*5+a];if(c<cells){if(counts[c]++==0)touched.push_back(c);}}
                }
                for(int c:touched)occupied[c]=(counts[c]>1);
                // The list is tiny and already ordered by the previous step.
                // Insertion sort keeps equal-degree identities in source order
                // without stable_sort's per-step temporary allocation.
                for(int rank=1;rank<humans;++rank) {
                    int h=order[rank],position=rank;
                    while(position>0&&degree_now[order[position-1]]<degree_now[h]) {
                        order[position]=order[position-1];--position;
                    }
                    order[position]=h;
                }
                if(keep_paths)std::copy(state.begin(),state.end(),previous_states.begin());
                for(int rank=0;rank<humans;++rank) {
                    int h=order[rank],current=state[h],goal=goals[h];
                    if(current==goal)continue;
                    int choices[5],n=0;bool goal_available=false;
                    for(int a=0;a<5;++a) {
                        int c=neighbors[current*5+a];
                        if(c<cells&&!occupied[c]){choices[n++]=c;if(c==goal)goal_available=true;}
                    }
                    if(goal_available){state[h]=goal;continue;}
                    if(n<=1)continue;
                    bool checked=false;int distance[5],minimum=std::numeric_limits<int>::max();
                    for(int a=0;a<n;++a) {
                        int c=choices[a];bool excluded=(c==current||(back[h]>=0&&back[h]!=current&&c==back[h]));
                        int d=excluded?std::numeric_limits<int>::max():std::abs(c%width-goal%width)+std::abs(c/width-goal/width);
                        distance[a]=d;minimum=std::min(minimum,d);if(!excluded)checked=true;
                    }
                    if(!checked){if(back[h]<0)return -2;state[h]=back[h];continue;}
                    int best=0;for(int a=0;a<n;++a)if(distance[a]==minimum)++best;
                    double base=(1.0-(n-best)*factors[h])/best;
                    double cumulative[5],total=0.0;
                    for(int a=0;a<n;++a){total+=(distance[a]==minimum?base:factors[h]);cumulative[a]=total;}
                    double draw=py_rng.random()*total;int chosen_index=0;
                    while(chosen_index<n-1&&draw>=cumulative[chosen_index])++chosen_index;
                    int chosen=choices[chosen_index];
                    if(chosen!=current){occupied[current]=false;back[h]=current;}
                    state[h]=chosen;
                }
                if(keep_paths)for(int h=0;h<humans;++h)if(previous_states[h]!=goals[h])paths[h].push_back(state[h]);
                int step_conflicts=0;
                for(int h=0;h<humans;++h) {
                    bool conflict=false;
                    for(int other=0;other<humans;++other)if(h!=other&&state[h]==state[other]){conflict=true;break;}
                    if(conflict)++step_conflicts;
                }
                conflicts+=step_conflicts;
                if(all_at_goal){settled=true;settled_conflicts=step_conflicts;}
            } else conflicts+=settled_conflicts;
            // Preserve both the source identity/index defect and its reward sum
            // inside the per-human loop, with penalties accumulated in rank order.
            for(int rank=0;rank<humans;++rank) {
                int h=order[rank];
                if(state[h]==next)reward-=2.0;
                if(state[h]==robot&&old_rank_states[rank]==next)reward-=2.0;
                reward_sum+=reward;
            }
            touch(next);bool any=false;double maximum=0.0;
            for(int a=0;a<4;++a)if(transitions[next*4+a]>=0) {
                double value=q[next*4+a];if(!any||value>maximum)maximum=value;any=true;
            }
            double current=q[robot*4+action];
            q[robot*4+action]+=alpha*(reward+gamma*maximum-current);
            robot=next;++steps;
        }
        rewards[episode]=reward_sum;
    }
    py_rng.save(python_state);*visited_count=created;*total_steps=steps;*conflict_count=conflicts;
    std::copy(state.begin(),state.end(),final_states);std::copy(back.begin(),back.end(),final_back);
    std::copy(order.begin(),order.end(),final_order);
    int64_t path_size=0;
    for(int h=0;h<humans;++h){path_lengths[h]=paths[h].size();path_size+=path_lengths[h];}
    *final_paths=new int32_t[path_size];
    int64_t offset=0;
    for(int h=0;h<humans;++h){std::copy(paths[h].begin(),paths[h].end(),*final_paths+offset);offset+=path_lengths[h];}
    return 0;
}

extern "C" void mdp_free_paths(int32_t* paths) {delete[] paths;}
