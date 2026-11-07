"""Time-expanded dynamic programming for minimum expected collision events.

Human trajectories are exogenous. Time zero is excluded; the goal is terminal.
Vertex and same-human head-on edge events use empirical forecast frequencies."""
from dataclasses import dataclass
import time
import numpy as np
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))

@dataclass
class ForecastCounts:
    vertex: np.ndarray
    reverse_edge: np.ndarray
    n_scenarios: int
    width: int
    height: int
    build_seconds: float

def forecast_counts(scenarios, shape):
    """Build integer event histograms; shape is (height, width)."""
    before = time.perf_counter()
    h = np.asarray(scenarios)
    if h.ndim != 4 or h.shape[-1] != 2 or h.shape[0] == 0 or (h.shape[2] == 0):
        raise ValueError('Expected nonempty scenario x human x time x xy')
    height, width = map(int, shape)
    if height <= 0 or width <= 0:
        raise ValueError('Grid dimensions must be positive')
    if not np.issubdtype(h.dtype, np.integer):
        if not np.all(np.isfinite(h)) or not np.all(h == np.floor(h)):
            raise ValueError('Forecast positions must be integer grid coordinates')
        h = h.astype(np.int64)
    else:
        h = h.astype(np.int64, copy=False)
    if np.any(h[..., 0] < 0) or np.any(h[..., 0] >= width) or np.any(h[..., 1] < 0) or np.any(h[..., 1] >= height):
        raise ValueError('Forecast leaves the grid')
    n, _, n_times, _ = h.shape
    n_cells = width * height
    cells = h[..., 1] * width + h[..., 0]
    timed = np.arange(n_times, dtype=np.int64)[None, None, :]
    vertex = np.bincount((timed * n_cells + cells).ravel(), minlength=n_times * n_cells).reshape(n_times, n_cells)
    dx = h[..., :-1, 0] - h[..., 1:, 0]
    dy = h[..., :-1, 1] - h[..., 1:, 1]
    cardinal = np.abs(dx) + np.abs(dy) == 1
    direction = np.select((dy == -1, dy == 1, dx == -1, dx == 1), (0, 1, 2, 3), default=0)
    index = (timed[..., 1:] * n_cells + cells[..., 1:]) * 4 + direction
    reverse_edge = np.bincount(index[cardinal], minlength=n_times * n_cells * 4)
    reverse_edge = reverse_edge.reshape(n_times, n_cells, 4)
    return ForecastCounts(vertex, reverse_edge, n, width, height, time.perf_counter() - before)

def plan_from_counts(counts, start, goal, allowed_states=None, allow_wait=False, horizon=None):
    """Globally minimize forecast expected count; break goal ties by arrival time.

    Within an equal-cost/equal-arrival-time tie, action order MOVES is fixed.
    The goal is terminal: reaching it ends the execution and its collision cost.
    """
    before = time.perf_counter()
    width, height = (counts.width, counts.height)
    n_cells = width * height
    horizon = counts.vertex.shape[0] - 1 if horizon is None else int(horizon)
    if horizon < 0 or horizon >= counts.vertex.shape[0]:
        raise ValueError('Requested horizon exceeds the forecasts')
    allowed = np.zeros(n_cells, dtype=bool)
    if allowed_states is None:
        allowed[:] = True
    else:
        for x, y in allowed_states:
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError('Allowed state outside grid')
            allowed[y * width + x] = True

    def cell(p):
        x, y = map(int, p)
        if not (0 <= x < width and 0 <= y < height) or not allowed[y * width + x]:
            raise ValueError('Start/goal must be allowed grid cells')
        return y * width + x
    source, target = (cell(start), cell(goal))
    if source == target:
        return {'path': [tuple(start)], 'forecast_expected_conflicts': 0.0, 'forecast_total_conflicts': 0, 'steps': 0, 'allow_wait': allow_wait, 'histogram_seconds': counts.build_seconds, 'dp_seconds': time.perf_counter() - before}
    y, x = np.divmod(np.arange(n_cells), width)
    moves = MOVES if allow_wait else MOVES[:4]
    incoming, legal = ([], [])
    for dx, dy in moves:
        sx, sy = (x - dx, y - dy)
        ok = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height) & allowed
        src = np.clip(sy, 0, height - 1) * width + np.clip(sx, 0, width - 1)
        ok &= allowed[src]
        incoming.append(src)
        legal.append(ok)
    incoming, legal = (np.asarray(incoming), np.asarray(legal))
    infinity = np.iinfo(np.int64).max // 4
    previous = np.full(n_cells, infinity, dtype=np.int64)
    previous[source] = 0
    parents = np.full((horizon + 1, n_cells), -1, dtype=np.int32)
    best_count, best_time = (infinity, None)
    destinations = np.arange(n_cells)
    for t in range(1, horizon + 1):
        values = previous[incoming] + counts.vertex[t][None, :]
        for action in range(4):
            values[action] += counts.reverse_edge[t, incoming[action], action]
        values[~legal] = infinity
        actions = values.argmin(axis=0)
        current = values[actions, destinations]
        parents[t] = incoming[actions, destinations]
        parents[t, current >= infinity] = -1
        if current[target] < best_count:
            best_count, best_time = (int(current[target]), t)
        current[target] = infinity
        previous = current
    if best_time is None:
        raise ValueError('No route reaches the goal within the prediction horizon')
    path = [target]
    for t in range(best_time, 0, -1):
        predecessor = int(parents[t, path[-1]])
        if predecessor < 0:
            raise AssertionError('Broken dynamic-programming predecessor')
        path.append(predecessor)
    path.reverse()
    if path[0] != source:
        raise AssertionError('Reconstructed route has wrong start')
    path = [(int(v % width), int(v // width)) for v in path]
    return {'path': path, 'forecast_expected_conflicts': best_count / counts.n_scenarios, 'forecast_total_conflicts': best_count, 'steps': best_time, 'allow_wait': bool(allow_wait), 'histogram_seconds': counts.build_seconds, 'dp_seconds': time.perf_counter() - before}

def time_expanded_plan(scenarios, start, goal, shape, allowed_states=None, allow_wait=False, horizon=None):
    if not allow_wait:
        from ._sparse import sparse_plan
        # Materialize iterables once because an unavailable optional backend
        # falls back to the dense implementation after validating the input.
        if allowed_states is not None:
            allowed_states = tuple(allowed_states)
        result = sparse_plan(scenarios, start, goal, shape, allowed_states, horizon)
        if result is not None:
            return result
    counts = forecast_counts(scenarios, shape)
    return plan_from_counts(counts, start, goal, allowed_states, allow_wait, horizon)

def direct_events(path, scenarios):
    """Per-scenario event counts; logical OR avoids double-counting wait contact."""
    p = np.asarray(path)
    h = np.asarray(scenarios)[:, :, :len(p)]
    vertex = np.all(h[:, :, 1:] == p[None, None, 1:], axis=-1)
    swap = np.all(h[:, :, 1:] == p[None, None, :-1], axis=-1) & np.all(h[:, :, :-1] == p[None, None, 1:], axis=-1)
    return np.count_nonzero(vertex | swap, axis=(1, 2))
