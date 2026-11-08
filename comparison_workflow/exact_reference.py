"""Independent exact cell--time Dijkstra reference for empirical event count.

This module deliberately imports neither the DP implementation nor its event
histogram builders.  Vertex visits and same-human reverse transitions are
aggregated directly from raw forecast trajectories into sparse dictionaries.
Search labels are ordered by (integer event count, arrival time), so the first
goal popped has the minimum count and earliest arrival among count ties.

``forbid_revisits=True`` is an exact *small-instance* mechanism ablation.  Its
labels additionally retain the complete set of visited cells; state space can
grow exponentially.  The ordinary reference permits temporal revisits.
"""

from __future__ import annotations

from collections import deque
import heapq
import numbers
import time

import numpy as np


_MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))


def _costs(forecasts, shape, horizon):
    """Return sparse vertex and robot-directed swap costs from stable IDs."""
    human = np.asarray(forecasts)
    if human.ndim != 4 or human.shape[-1] != 2 or not human.shape[0] or not human.shape[2]:
        raise ValueError("Expected nonempty scenario x human x time x xy")
    height, width = map(int, shape)
    if height < 1 or width < 1:
        raise ValueError("Grid dimensions must be positive")
    if horizon < 0 or horizon >= human.shape[2]:
        raise ValueError("Requested horizon exceeds the forecasts")
    if not np.issubdtype(human.dtype, np.integer):
        if not np.all(np.isfinite(human)) or not np.all(human == np.floor(human)):
            raise ValueError("Forecast positions must be integer grid coordinates")
    if (np.any(human[..., 0] < 0) or np.any(human[..., 0] >= width)
            or np.any(human[..., 1] < 0) or np.any(human[..., 1] >= height)):
        raise ValueError("Forecast leaves the grid")
    human = human[:, :, :horizon + 1].astype(np.int64, copy=False)
    grid = width * height
    # Signed encoding is essential for unsigned-coordinate input.
    cells = human[..., 1] * width + human[..., 0]
    layers = np.arange(1, horizon + 1, dtype=np.int64)[None, None, :]
    keys, counts = np.unique((layers * grid + cells[..., 1:]).ravel(), return_counts=True)
    vertex = dict(zip(map(int, keys), map(int, counts)))
    difference = np.abs(human[..., 1:, :] - human[..., :-1, :]).sum(axis=-1)
    cardinal = difference == 1
    # A human q -> p creates the reverse event for a robot p -> q.
    keys = ((layers * grid + cells[..., 1:]) * grid + cells[..., :-1])[cardinal]
    keys, counts = np.unique(keys, return_counts=True)
    reverse = dict(zip(map(int, keys), map(int, counts)))
    return vertex, reverse, int(human.shape[0])


def solve(problem, forecasts, *, allow_wait=False, forbid_revisits=False):
    """Solve the exact empirical-count problem without using the DP code.

    ``problem`` follows :class:`comparison_workflow.core.Problem`.  Forecast
    layout is (scenario, stable human ID, time including zero, xy).  A route
    ends at its first goal visit.  Time zero and post-arrival exposure are not
    scored.  All timings include work within this call, and exclude forecasting
    and compilation/imports.  ``retained_states`` counts unique search labels
    discovered, while ``expanded_states`` counts non-stale labels popped.
    Neither count includes the independent sparse event dictionaries.

    No feasible route raises ``ValueError`` just as the DP does.  Equal-count,
    equal-arrival routes may differ from the DP because heap tie ordering is
    independent of the DP's predecessor/action order.
    """
    started = time.perf_counter()
    height, width = map(int, problem.shape)
    horizon = problem.horizon
    if isinstance(horizon, bool) or not isinstance(horizon, numbers.Integral):
        raise ValueError("Horizon must be a nonnegative integer")
    horizon = int(horizon)
    grid = width * height
    allowed = set(map(tuple, problem.allowed_states))

    def encode(point):
        if (len(point) != 2 or any(isinstance(x, bool) or not isinstance(x, numbers.Integral)
                                  for x in point)):
            raise ValueError("Start/goal must be integer grid cells")
        x, y = map(int, point)
        if not 0 <= x < width or not 0 <= y < height or (x, y) not in allowed:
            raise ValueError("Start/goal must be allowed grid cells")
        return y * width + x

    source, goal = encode(problem.start), encode(problem.goal)
    vertex, reverse, scenarios = _costs(forecasts, problem.shape, horizon)
    cost_build_seconds = time.perf_counter() - started
    search_started = time.perf_counter()
    neighbors = {}
    for x, y in sorted(allowed):
        cell = y * width + x
        adjacent = [(y + dy) * width + x + dx for dx, dy in _MOVES
                    if (x + dx, y + dy) in allowed]
        neighbors[cell] = adjacent
    # An independent reverse BFS supplies only a deadline lower bound.  It
    # never supplies risk values or DP labels, and cannot change the optimum.
    distance = {goal: 0}
    pending = deque([goal])
    while pending:
        cell = pending.popleft()
        for neighbor in neighbors[cell]:
            if neighbor not in distance:
                distance[neighbor] = distance[cell] + 1
                pending.append(neighbor)
    if distance.get(source, horizon + 1) > horizon:
        raise ValueError("No route reaches the goal within the prediction horizon")

    initial = (0, source, 1 << source if forbid_revisits else 0)
    costs = {initial: 0}
    parents = {}
    queue = [(0, *initial)]
    expanded = 0
    peak_queue = 1
    while queue:
        risk, time_index, cell, visited = heapq.heappop(queue)
        label = (time_index, cell, visited)
        if risk != costs[label]:
            continue
        expanded += 1
        if cell == goal:
            path = []
            while True:
                path.append((label[1] % width, label[1] // width))
                if label == initial:
                    break
                label = parents[label]
            path.reverse()
            return {
                "path": path,
                "steps": time_index,
                "forecast_total_conflicts": risk,
                "forecast_expected_conflicts": risk / scenarios,
                "allow_wait": bool(allow_wait),
                "forbid_revisits": bool(forbid_revisits),
                "cost_build_seconds": cost_build_seconds,
                "search_seconds": time.perf_counter() - search_started,
                "total_seconds": time.perf_counter() - started,
                "expanded_states": expanded,
                "retained_states": len(costs),
                "peak_queue_states": peak_queue,
                "vertex_cost_entries": len(vertex),
                "reverse_cost_entries": len(reverse),
            }
        next_time = time_index + 1
        adjacent = neighbors[cell] + ([cell] if allow_wait else [])
        for neighbor in adjacent:
            if next_time + distance.get(neighbor, horizon + 1) > horizon:
                continue
            bit = 1 << neighbor if forbid_revisits else 0
            if forbid_revisits and visited & bit:
                continue
            successor = (next_time, neighbor, visited | bit)
            count = vertex.get(next_time * grid + neighbor, 0)
            if neighbor != cell:
                count += reverse.get((next_time * grid + cell) * grid + neighbor, 0)
            candidate = risk + count
            if successor not in costs or candidate < costs[successor]:
                costs[successor] = candidate
                parents[successor] = (time_index, cell, visited)
                heapq.heappush(queue, (candidate, *successor))
        peak_queue = max(peak_queue, len(queue))
    raise ValueError("No route reaches the goal within the prediction horizon")


def plan(problem, forecasts, rng):
    """Comparison-workflow callable; RNG is intentionally unused."""
    return solve(problem, forecasts)
