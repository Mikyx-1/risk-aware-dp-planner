// Sequential implementation of the released HumanAgent/MultiHumanSimulator
// transition rules. Source inputs, not source Python bodies, are used here.
// No fast-math: floating point accumulation follows Python random.choices.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <vector>
#include "compact_layout.hpp"

// The state layout and 53-bit double conversion match Python's random.Random.
// Random choices are generated only when a stochastic transition needs them.
struct PythonMT19937 {
    uint32_t words[624];
    int index;

    explicit PythonMT19937(const uint32_t* state) : index(int(state[624])) {
        std::copy(state, state + 624, words);
    }

    uint32_t next_u32() {
        if (index >= 624) {
            for (int i = 0; i < 624; ++i) {
                uint32_t y = (words[i] & 0x80000000U)
                    | (words[(i + 1) % 624] & 0x7fffffffU);
                words[i] = words[(i + 397) % 624] ^ (y >> 1)
                    ^ ((y & 1U) ? 0x9908b0dfU : 0U);
            }
            index = 0;
        }
        uint32_t value = words[index++];
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680U;
        value ^= (value << 15) & 0xefc60000U;
        value ^= value >> 18;
        return value;
    }

    double random() {
        uint32_t a = next_u32() >> 5;
        uint32_t b = next_u32() >> 6;
        return (double(a) * 67108864.0 + double(b))
            * (1.0 / 9007199254740992.0);
    }

    void save(uint32_t* state) const {
        std::copy(words, words + 624, state);
        state[624] = uint32_t(index);
    }
};

// Expose the identical stream operation for exact output/state verification.
extern "C" int generate_python_random(
    uint32_t* mt_state, int64_t count, double* output) {
    if (mt_state[624] > 624 || count < 0) return -3;
    PythonMT19937 rng(mt_state);
    for (int64_t i = 0; i < count; ++i) output[i] = rng.random();
    rng.save(mt_state);
    return 0;
}

// One transition engine serves both retained forecasts and streaming counts.
// Sinks observe completed joint states in stable human-ID column order; the
// priority permutation is used only for executing the released transition rule.
template <typename Sink>
int simulate_impl(
    int scenarios, int steps, int humans, int grid_size, int width,
    bool reset_scenarios,
    const int32_t* starts, const int32_t* goals, const double* factors,
    const int32_t* neighbors, const int32_t* degrees,
    const int32_t* initial_back, const int32_t* initial_order,
    uint32_t* mt_state, int64_t max_draws, Sink& sink, int64_t* consumed) {
    if (mt_state[624] > 624) return -3;
    PythonMT19937 rng(mt_state);
    std::vector<int32_t> state(humans), back(initial_back, initial_back+humans);
    std::vector<int32_t> order(initial_order, initial_order+humans);
    std::vector<int> counts(grid_size+1);
    std::vector<unsigned char> occupied(grid_size+1);
    int64_t used = 0;
    for (int scenario=0; scenario<scenarios; ++scenario) {
        std::copy(starts, starts+humans, state.begin());
        // Legacy mode carries hidden state. Independent reset mode uses the
        // identical transition rule, with a fresh default state per scenario.
        if (reset_scenarios) {
            std::fill(back.begin(), back.end(), -1);
            for (int h=0; h<humans; ++h) order[h]=h;
        }
        sink.record(scenario, 0, state, order);
        for (int time=0; time<steps; ++time) {
            std::fill(counts.begin(), counts.end(), 0);
            for (int h=0; h<humans; ++h)
                for (int a=0; a<5; ++a) {
                    int c=neighbors[state[h]*5+a];
                    if (c < grid_size) ++counts[c];
                }
            for (int c=0; c<=grid_size; ++c) occupied[c]=(counts[c]>1);
            std::stable_sort(order.begin(), order.end(), [&](int a,int b) {
                return degrees[state[a]] > degrees[state[b]];
            });
            for (int rank=0; rank<humans; ++rank) {
                int h=order[rank], current=state[h], goal=goals[h];
                if (current==goal) continue;
                int candidates[5], number=0;
                bool goal_available=false;
                for (int a=0; a<5; ++a) {
                    int next=neighbors[current*5+a];
                    if (next<grid_size && !occupied[next]) {
                        candidates[number++]=next;
                        if (next==goal) goal_available=true;
                    }
                }
                // These source early-return branches do not modify back/occupied.
                if (goal_available) {state[h]=goal;continue;}
                if (number<=1) continue;
                bool checked=false;
                int distances[5], minimum=std::numeric_limits<int>::max();
                for (int a=0; a<number; ++a) {
                    int next=candidates[a];
                    bool excluded=(next==current || (back[h]>=0 && back[h]!=current && next==back[h]));
                    int d=excluded ? std::numeric_limits<int>::max()
                        : std::abs(next%width-goal%width)+std::abs(next/width-goal/width);
                    distances[a]=d;
                    minimum=std::min(minimum,d);
                    if (!excluded) checked=true;
                }
                if (!checked) {
                    if (back[h]<0) return -2;
                    state[h]=back[h];
                    continue;
                }
                int best=0;
                for (int a=0;a<number;++a) if (distances[a]==minimum) ++best;
                double value=1.0-(number-best)*factors[h];
                double base=value/best;
                double cumulative[5], total=0.0;
                for (int a=0;a<number;++a) {
                    total += (distances[a]==minimum ? base : factors[h]);
                    cumulative[a]=total;
                }
                if (used>=max_draws) return -1;
                double draw=rng.random()*total;
                ++used;
                // Python choices uses bisect_right(..., hi=len(candidates)-1).
                int action=0;
                while (action<number-1 && draw>=cumulative[action]) ++action;
                int chosen=candidates[action];
                if (chosen!=current) {
                    occupied[current]=false;
                    back[h]=current;
                }
                state[h]=chosen;
            }
            sink.record(scenario, time+1, state, order);
        }
        sink.finish(scenario, back, order);
    }
    rng.save(mt_state);
    *consumed=used;
    return 0;
}

struct ForecastSink {
    int steps, humans;
    int32_t *cells, *orders, *backs;

    void record(int scenario, int time, const std::vector<int32_t>& state,
                const std::vector<int32_t>& order) {
        int64_t offset = (int64_t(scenario)*(int64_t(steps)+1)+time)*humans;
        for (int h=0; h<humans; ++h) {
            cells[offset+h] = state[h];
            orders[offset+h] = order[h];
        }
    }
    void finish(int scenario, const std::vector<int32_t>& back,
                const std::vector<int32_t>&) {
        std::copy(back.begin(), back.end(), backs+int64_t(scenario)*humans);
    }
};

struct CountSink {
    int width, horizon, stride;
    const int32_t *ds, *dg;
    const int64_t* offsets;
    int64_t *vertex, *edge;
    int64_t *transition_sumsq;
    int32_t *final_back, *final_order;
    std::vector<int32_t> previous;
    std::vector<int32_t> frame_counts;
    std::vector<int64_t> touched;

    void count_moment(int64_t index) {
        if (!frame_counts[index]) touched.push_back(index);
        ++frame_counts[index];
    }

    void record(int, int time, const std::vector<int32_t>& state,
                const std::vector<int32_t>&) {
        if (time) {
            for (size_t h=0; h<state.size(); ++h) {
                compact_add_transition(time, previous[h], state[h], width,
                    horizon, stride, ds, dg, offsets, vertex, edge);
                if (!frame_counts.empty()) {
                    int old=previous[h], after=state[h];
                    int64_t node=compact_index(time, after, horizon, stride,
                                               ds, dg, offsets);
                    if (node>=0)
                        for (int action=0; action<4; ++action)
                            count_moment(4*node+action);
                    int dx=old%width-after%width, dy=old/width-after/width;
                    if (std::abs(dx)+std::abs(dy)==1) {
                        node=compact_index(time, old, horizon, stride, ds, dg, offsets);
                        if (node>=0) {
                            int action=dy==-1 ? 0 : dy==1 ? 1 : dx==-1 ? 2 : 3;
                            count_moment(4*node+action);
                        }
                    }
                }
            }
            for (int64_t index : touched) {
                int64_t count=frame_counts[index];
                transition_sumsq[index] += count*count;
                frame_counts[index]=0;
            }
            touched.clear();
        }
        // Time zero is deliberately unscored, but resets scenario positions.
        previous = state;
    }
    void finish(int, const std::vector<int32_t>& back,
                const std::vector<int32_t>& order) {
        std::copy(back.begin(), back.end(), final_back);
        std::copy(order.begin(), order.end(), final_order);
    }
};

extern "C" int simulate_mt(
    int scenarios, int steps, int humans, int grid_size, int width,
    int reset_scenarios,
    const int32_t* starts, const int32_t* goals, const double* factors,
    const int32_t* neighbors, const int32_t* degrees,
    const int32_t* initial_back, const int32_t* initial_order,
    uint32_t* mt_state, int64_t max_draws,
    int32_t* output_cells, int32_t* output_order, int32_t* output_back,
    int64_t* consumed) {
    try {
        ForecastSink sink{steps, humans, output_cells, output_order, output_back};
        return simulate_impl(scenarios, steps, humans, grid_size, width,
            reset_scenarios!=0,
            starts, goals, factors, neighbors, degrees, initial_back,
            initial_order, mt_state, max_draws, sink, consumed);
    } catch (const std::exception&) {
        return -4;
    }
}

extern "C" int simulate_counts_mt(
    int scenarios, int steps, int humans, int grid_size, int width,
    int reset_scenarios,
    const int32_t* starts, const int32_t* goals, const double* factors,
    const int32_t* neighbors, const int32_t* degrees,
    const int32_t* initial_back, const int32_t* initial_order,
    uint32_t* mt_state, int64_t max_draws, int stride, int moments,
    const int32_t* ds, const int32_t* dg, const int64_t* offsets,
    int64_t* vertex, int64_t* reverse_edge, int64_t* transition_sumsq,
    int32_t* final_back, int32_t* final_order, int64_t* consumed) {
    try {
        CountSink sink{width, steps, stride, ds, dg, offsets, vertex,
                       reverse_edge, transition_sumsq, final_back, final_order,
                       {}, {}, {}};
        if (moments) sink.frame_counts.resize(4*offsets[grid_size], 0);
        return simulate_impl(scenarios, steps, humans, grid_size, width,
            reset_scenarios!=0,
            starts, goals, factors, neighbors, degrees, initial_back,
            initial_order, mt_state, max_draws, sink, consumed);
    } catch (const std::exception&) {
        return -4;
    }
}
