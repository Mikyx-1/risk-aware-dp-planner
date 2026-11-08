// Exact count DP with cell-major arithmetic state indexing and byte parents.
#include "compact_layout.hpp"
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <exception>
#include <limits>
#include <vector>

extern "C" int compact_count_encoded(
    int scenarios, int frames, int humans, int width, int horizon, int stride,
    const int32_t* cells, const int32_t* ds, const int32_t* dg,
    const int64_t* offsets, int64_t* vertex, int64_t* edge) {
    for (int s = 0; s < scenarios; ++s) {
        const int64_t base = int64_t(s) * frames * humans;
        for (int t = 0; t <= horizon; ++t)
            for (int h = 0; h < humans; ++h) {
                int after = cells[base + int64_t(t) * humans + h];
                int old = t ? cells[base + int64_t(t - 1) * humans + h] : after;
                compact_add_transition(t, old, after, width, horizon, stride,
                                       ds, dg, offsets, vertex, edge);
            }
    }
    return 0;
}

extern "C" int compact_plan(
    int width, int height, int horizon, int source, int target, int stride,
    const int32_t* ds, const int32_t* dg, const int64_t* offsets,
    const int64_t* vertex, const int64_t* edge, int32_t* output,
    int64_t* stats) {
    try {
        const int cells = width * height;
        const int64_t nodes = offsets[cells];
        const int dx[5] = {0, 0, -1, 1, 0}, dy[5] = {-1, 1, 0, 0, 0};
        const int actions = stride == 1 ? 5 : 4;
        const int64_t infinity = std::numeric_limits<int64_t>::max() / 4;
        std::vector<int64_t> previous(cells, infinity), current(cells, infinity);
        std::vector<uint8_t> parents(nodes, 255);
        previous[source] = 0;
        int best_time = -1;
        int64_t best_cost = infinity;
        for (int t = 1; t <= horizon; ++t) {
            std::fill(current.begin(), current.end(), infinity);
            for (int v = 0; v < cells; ++v) {
                int64_t node = compact_index(t, v, horizon, stride, ds, dg, offsets);
                if (node < 0) continue;
                for (int a = 0; a < actions; ++a) {
                    int x = v % width - dx[a], y = v / width - dy[a];
                    if (x < 0 || y < 0 || x >= width || y >= height) continue;
                    int u = y * width + x;
                    if (u == target || previous[u] >= infinity) continue;
                    int64_t value = previous[u] + vertex[node];
                    if (a < 4) value += edge[node * 4 + a];
                    if (value < current[v]) {
                        current[v] = value;
                        parents[node] = uint8_t(a);
                    }
                }
            }
            if (current[target] < best_cost) {
                best_time = t;
                best_cost = current[target];
            }
            current[target] = infinity;
            current.swap(previous);
        }
        if (best_time < 0) return 1;
        int v = target;
        for (int t = best_time; t >= 0; --t) {
            output[t] = v;
            if (!t) break;
            int64_t node = compact_index(t, v, horizon, stride, ds, dg, offsets);
            if (node < 0 || parents[node] >= actions) return 2;
            int a = parents[node];
            v -= dy[a] * width + dx[a];
        }
        if (v != source) return 2;
        stats[0] = best_time;
        stats[1] = best_cost;
        return 0;
    } catch (const std::exception&) {
        return 3;
    }
}

// Certificate subproblem: real per-transition weights on the same feasible DAG.
extern "C" int compact_weighted_plan(
    int width, int height, int horizon, int source, int target, int stride,
    const int32_t* ds, const int32_t* dg, const int64_t* offsets,
    const double* weights, int32_t* output, double* stats) {
    try {
        const int cells = width * height;
        const int64_t nodes = offsets[cells];
        const int dx[4] = {0, 0, -1, 1}, dy[4] = {-1, 1, 0, 0};
        const double infinity = std::numeric_limits<double>::infinity();
        std::vector<double> previous(cells, infinity), current(cells, infinity);
        std::vector<uint8_t> parents(nodes, 255);
        previous[source] = 0;
        int best_time = -1;
        double best_cost = infinity;
        for (int t = 1; t <= horizon; ++t) {
            std::fill(current.begin(), current.end(), infinity);
            for (int v = 0; v < cells; ++v) {
                int64_t node = compact_index(t, v, horizon, stride, ds, dg, offsets);
                if (node < 0) continue;
                for (int a = 0; a < 4; ++a) {
                    int x = v % width - dx[a], y = v / width - dy[a];
                    if (x < 0 || y < 0 || x >= width || y >= height) continue;
                    int u = y * width + x;
                    if (u == target || previous[u] == infinity) continue;
                    double value = previous[u] + weights[node * 4 + a];
                    if (value < current[v]) {
                        current[v] = value;
                        parents[node] = uint8_t(a);
                    }
                }
            }
            if (current[target] < best_cost) {
                best_time = t;
                best_cost = current[target];
            }
            current[target] = infinity;
            current.swap(previous);
        }
        if (best_time < 0) return 1;
        int v = target;
        for (int t = best_time; t >= 0; --t) {
            output[t] = v;
            if (!t) break;
            int64_t node = compact_index(t, v, horizon, stride, ds, dg, offsets);
            if (node < 0 || parents[node] >= 4) return 2;
            int a = parents[node];
            v -= dy[a] * width + dx[a];
        }
        if (v != source) return 2;
        stats[0] = best_time;
        stats[1] = best_cost;
        return 0;
    } catch (const std::exception&) {
        return 3;
    }
}

extern "C" void compact_kl_bounds(int64_t entries, double threshold,
    const double* means, double* lower, double* upper) {
    for (int64_t i = 0; i < entries; ++i) {
        const double p = means[i];
        if (p <= 0) {
            lower[i] = 0;
            upper[i] = -std::expm1(-threshold);
        } else if (p >= 1) {
            lower[i] = std::exp(-threshold);
            upper[i] = 1;
        } else {
            auto kl = [p](double q) {
                return p * std::log(p / q)
                    + (1 - p) * (std::log1p(-p) - std::log1p(-q));
            };
            double left = 0, right = p;
            for (int iter = 0; iter < 48; ++iter) {
                double q = (left + right) / 2;
                if (kl(q) > threshold) left = q;
                else right = q;
            }
            lower[i] = left;
            left = p;
            right = 1;
            for (int iter = 0; iter < 48; ++iter) {
                double q = (left + right) / 2;
                if (kl(q) > threshold) right = q;
                else left = q;
            }
            upper[i] = right;
        }
    }
}
