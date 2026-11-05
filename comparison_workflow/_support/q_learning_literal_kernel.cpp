// Original Q-learning transition/update rules, using NumPy's own bit generator.
#include <cmath>
#include <cstdint>
#include <limits>
#include <numpy/random/bitgen.h>

static uint32_t interval32(bitgen_t* rng, uint32_t maximum, uint64_t& raw_draws) {
    if (maximum==0) return 0; // RandomState.choice of a singleton consumes no draw.
    uint32_t mask=maximum;
    mask|=mask>>1;mask|=mask>>2;mask|=mask>>4;mask|=mask>>8;mask|=mask>>16;
    uint32_t value;
    do {value=rng->next_uint32(rng->state)&mask;++raw_draws;} while(value>maximum);
    return value;
}

extern "C" int q_learning_literal(
    int cells,int actions,int episodes,int start,int goal,
    const int32_t* transitions,const double* rewards,
    double alpha,double gamma,double epsilon,bitgen_t* rng,
    double* q,double* episode_rewards,int64_t* episode_steps,
    int32_t* visited_order,int32_t* visited_count,uint64_t* choice_uint32_draws) {
    // q entries initialize to zero. Separate visitation flags record dict order.
    unsigned char* seen=new unsigned char[cells]();
    int created=0;
    uint64_t raw_draws=0;
    auto touch=[&](int state) {if(!seen[state]) {seen[state]=1;visited_order[created++]=state;}};
    for(int episode=0;episode<episodes;++episode) {
        int state=start;
        double reward_sum=0.0;
        int64_t steps=0;
        // Source t=1 is never incremented: its nominal100-step limit is inert.
        while(state!=goal) {
            touch(state);
            int legal[4],number=0;
            for(int action=0;action<actions;++action)
                if(transitions[state*actions+action]>=0) legal[number++]=action;
            double explore=rng->next_double(rng->state);
            int candidates[4],count=0;
            if(explore<epsilon) {
                for(int index=0;index<number;++index) candidates[count++]=legal[index];
            } else {
                if(number==0) {delete[]seen;return -1;}
                double maximum=q[state*actions+legal[0]];
                for(int index=1;index<number;++index) {
                    double value=q[state*actions+legal[index]];
                    if(value>maximum) maximum=value;
                }
                for(int index=0;index<number;++index) {
                    double value=q[state*actions+legal[index]];
                    // Finite-value np.isclose defaults: atol1e-8, rtol1e-5.
                    if(std::fabs(value-maximum)<=1e-8+1e-5*std::fabs(maximum) || value==maximum)
                        candidates[count++]=legal[index];
                }
            }
            if(count==0) {delete[]seen;return -1;}
            int action=candidates[interval32(rng,count-1,raw_draws)];
            int next=transitions[state*actions+action];
            double reward=rewards[state*actions+action];
            reward_sum+=reward;
            touch(next);
            double next_max=0.0;
            bool any=false;
            for(int other=0;other<actions;++other) if(transitions[next*actions+other]>=0) {
                double value=q[next*actions+other];
                if(!any || value>next_max) next_max=value;
                any=true;
            }
            double current=q[state*actions+action];
            q[state*actions+action]+=alpha*(reward+gamma*next_max-current);
            state=next;
            ++steps;
        }
        episode_rewards[episode]=reward_sum;
        episode_steps[episode]=steps;
    }
    delete[]seen;
    *visited_count=created;
    *choice_uint32_draws=raw_draws;
    return 0;
}
