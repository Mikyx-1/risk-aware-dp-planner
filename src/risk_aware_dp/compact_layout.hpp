// Arithmetic indexing of deadline-feasible cell/time states. No time-grid table.
#pragma once
#include <cstdint>
#include <cstdlib>

inline int64_t compact_index(int t, int cell, int horizon, int stride,
                             const int32_t* ds, const int32_t* dg,
                             const int64_t* offsets) {
    if (ds[cell] < 0 || dg[cell] < 0 || t < ds[cell] ||
        t > horizon - dg[cell] || (t - ds[cell]) % stride) return -1;
    return offsets[cell] + (t - ds[cell]) / stride;
}

// Human old -> after creates a robot swap on after -> old. The compact
// edge histogram belongs to the ROBOT DESTINATION state (t, old).
inline void compact_add_transition(int t, int old, int after, int width,
                                   int horizon, int stride, const int32_t* ds,
                                   const int32_t* dg, const int64_t* offsets,
                                   int64_t* vertex, int64_t* edge) {
    if (!t) return;  // Time zero is excluded from the task's collision cost.
    int64_t node = compact_index(t, after, horizon, stride, ds, dg, offsets);
    if (node >= 0) ++vertex[node];
    int dx = old % width - after % width;
    int dy = old / width - after / width;
    if (std::abs(dx) + std::abs(dy) != 1) return;
    node = compact_index(t, old, horizon, stride, ds, dg, offsets);
    if (node >= 0) {
        int action = dy == -1 ? 0 : dy == 1 ? 1 : dx == -1 ? 2 : 3;
        ++edge[4 * node + action];
    }
}
