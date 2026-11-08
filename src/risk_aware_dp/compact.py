"""Exact deadline-slack representation of forecast event counts and DP states.

Cell v needs only times d_start[v] + k * stride <= H - d_goal[v]. Prefix
offsets give O(1) state indices using O(V) metadata, without an H-by-V lookup.
Unlike the dense counts, reverse_edge is indexed by ROBOT DESTINATION: a
human transition old -> after contributes to state (time, old), action old-after.
"""
from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import hashlib
import operator
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .planning import MOVES

HERE = Path(__file__).resolve().parent
_LIBRARY = None
_UNAVAILABLE = False


def _integer(value, name, minimum=0):
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer') from exc
    if value < minimum or value >= np.iinfo(np.int32).max:
        raise ValueError(f'{name} is outside the supported integer range')
    return value


def _coordinate(point, width, height, name):
    try:
        x, y = point
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be an (x, y) pair') from exc
    x, y = _integer(x, name), _integer(y, name)
    if x >= width or y >= height:
        raise ValueError(f'{name} is outside the grid')
    return y * width + x


@dataclass
class CompactLayout:
    width: int
    height: int
    horizon: int
    source: int
    target: int
    allow_wait: bool
    allowed: np.ndarray
    distance_start: np.ndarray
    distance_goal: np.ndarray
    offsets: np.ndarray
    build_seconds: float

    @property
    def n_states(self):
        return int(self.offsets[-1])

    @property
    def stride(self):
        return 1 if self.allow_wait else 2

    @property
    def ds(self):
        return self.distance_start

    @property
    def dg(self):
        return self.distance_goal

    @property
    def nbytes(self):
        return sum(array.nbytes for array in
                   (self.allowed, self.distance_start, self.distance_goal,
                    self.offsets))

    def validate(self):
        """Validate public layout arrays before using them as native pointers."""
        width, height = _integer(self.width, 'width', 1), _integer(self.height, 'height', 1)
        horizon = _integer(self.horizon, 'horizon')
        cells = width * height
        if cells >= np.iinfo(np.int32).max:
            raise ValueError('Grid exceeds the native cell-index range')
        for array, dtype, shape in (
                (self.allowed, np.uint8, (cells,)),
                (self.distance_start, np.int32, (cells,)),
                (self.distance_goal, np.int32, (cells,)),
                (self.offsets, np.int64, (cells + 1,))):
            if (not isinstance(array, np.ndarray) or array.shape != shape or
                    array.dtype != dtype or not array.flags.c_contiguous):
                raise ValueError('Compact layout arrays must have their prepared shapes and dtypes')
        source = _integer(self.source, 'source')
        target = _integer(self.target, 'target')
        if not (source < cells and target < cells):
            raise ValueError('Compact endpoints must be inside the grid')
        ds, dg = self.distance_start, self.distance_goal
        blocked = self.allowed == 0
        if (np.any(self.allowed > 1) or np.any(ds < -1) or np.any(dg < -1)
                or np.any(ds >= cells) or np.any(dg >= cells)
                or np.any(blocked & ((ds >= 0) | (dg >= 0)))):
            raise ValueError('Compact distances must agree with traversable cells')
        feasible = (ds >= 0) & (dg >= 0) & (ds.astype(np.int64) + dg <= horizon)
        sizes = np.zeros(cells, dtype=np.int64)
        sizes[feasible] = (horizon - dg[feasible] - ds[feasible]) // self.stride + 1
        if (self.offsets[0] != 0 or
                np.any(self.offsets[1:] - self.offsets[:-1] != sizes) or
                not self.allowed[self.source] or not self.allowed[self.target] or
                ds[self.source] != 0 or dg[self.target] != 0):
            raise ValueError('Compact layout offsets or endpoints are inconsistent')
        return self

    def index(self, t, cell):
        """Return a compact index or -1 for a cell/time outside the corridor."""
        if not 0 <= cell < self.width * self.height:
            return -1
        start, goal = int(self.distance_start[cell]), int(self.distance_goal[cell])
        if (start < 0 or goal < 0 or t < start or t > self.horizon - goal
                or (t - start) % self.stride):
            return -1
        return int(self.offsets[cell]) + (t - start) // self.stride


@dataclass
class CompactCounts:
    vertex: np.ndarray
    reverse_edge: np.ndarray
    n_scenarios: int
    layout: CompactLayout
    build_seconds: float

    @property
    def width(self):
        return self.layout.width

    @property
    def height(self):
        return self.layout.height

    @property
    def nbytes(self):
        return self.vertex.nbytes + self.reverse_edge.nbytes


def _distances(root, allowed, width, height):
    distances = np.full(width * height, -1, dtype=np.int32)
    distances[root] = 0
    pending = deque([root])
    while pending:
        cell = pending.popleft()
        x, y = cell % width, cell // width
        distance = int(distances[cell]) + 1
        for dx, dy in MOVES[:4]:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            neighbor = ny * width + nx
            if allowed[neighbor] and distances[neighbor] < 0:
                distances[neighbor] = distance
                pending.append(neighbor)
    return distances


def prepare_layout(shape, start, goal, allowed_states=None, horizon=80,
                   allow_wait=False):
    """Prepare a slack-indexed superset of all deadline-feasible route states.

    Four-neighbor grids are bipartite: without waiting only one time parity is
    reachable at each cell. Distances use obstacles, rather than Manhattan
    distance, so the pruning remains useful on maps with detours.
    """
    before = time.perf_counter()
    try:
        height, width = shape
    except (TypeError, ValueError) as exc:
        raise ValueError('shape must be (height, width)') from exc
    height, width = _integer(height, 'height', 1), _integer(width, 'width', 1)
    horizon = _integer(horizon, 'horizon')
    cells = height * width
    if cells >= np.iinfo(np.int32).max:
        raise ValueError('Grid exceeds the native cell-index range')
    allowed = np.ones(cells, dtype=np.uint8)
    if allowed_states is not None:
        allowed[:] = 0
        for point in allowed_states:
            allowed[_coordinate(point, width, height, 'allowed state')] = 1
    source = _coordinate(start, width, height, 'start')
    target = _coordinate(goal, width, height, 'goal')
    if not allowed[source] or not allowed[target]:
        raise ValueError('Start/goal must be allowed grid cells')
    ds = _distances(source, allowed, width, height)
    if ds[target] < 0 or ds[target] > horizon:
        raise ValueError('No route reaches the goal within the prediction horizon')
    dg = _distances(target, allowed, width, height)
    stride = 1 if allow_wait else 2
    sizes = np.zeros(cells, dtype=np.int64)
    feasible = (ds >= 0) & (dg >= 0) & (ds.astype(np.int64) + dg <= horizon)
    sizes[feasible] = (horizon - dg[feasible] - ds[feasible]) // stride + 1
    offsets = np.empty(cells + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(sizes, out=offsets[1:])
    return CompactLayout(width, height, horizon, source, target, bool(allow_wait),
                         allowed, ds, dg, offsets, time.perf_counter() - before)


def load_kernel():
    """Return the optional native implementation; Python uses the same layout."""
    global _LIBRARY, _UNAVAILABLE
    if _UNAVAILABLE:
        return None
    if _LIBRARY is not None:
        return _LIBRARY
    source, header = HERE / 'compact_kernel.cpp', HERE / 'compact_layout.hpp'
    stamp = hashlib.sha256(source.read_bytes() + header.read_bytes()).hexdigest()[:20]
    destination = Path(tempfile.gettempdir()) / f'risk_aware_dp_compact_{stamp}.so'
    if not destination.exists():
        compiler = shutil.which('g++')
        if compiler is None:
            _UNAVAILABLE = True
            return None
        try:
            with tempfile.TemporaryDirectory(prefix='planner_compact_build_') as directory:
                output = Path(directory) / 'kernel.so'
                subprocess.run([compiler, '-O3', '-std=c++17', '-shared', '-fPIC',
                                str(source), '-o', str(output)], check=True,
                               capture_output=True, text=True)
                output.replace(destination)
        except (OSError, subprocess.CalledProcessError):
            _UNAVAILABLE = True
            return None
    try:
        library = ctypes.CDLL(str(destination))
    except OSError:
        _UNAVAILABLE = True
        return None
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    library.compact_count_encoded.argtypes = [ctypes.c_int] * 6 + [i32] * 3 + [i64] * 3
    library.compact_count_encoded.restype = ctypes.c_int
    library.compact_plan.argtypes = [ctypes.c_int] * 6 + [i32] * 2 + [i64] * 3 + [i32, i64]
    library.compact_plan.restype = ctypes.c_int
    _LIBRARY = library
    return library


def _count_frame(t, previous, current, counts):
    if not t:
        return
    layout = counts.layout
    for old, after in zip(previous, current):
        old, after = int(old), int(after)
        node = layout.index(t, after)
        if node >= 0:
            counts.vertex[node] += 1
        dx = old % layout.width - after % layout.width
        dy = old // layout.width - after // layout.width
        if abs(dx) + abs(dy) == 1:
            node = layout.index(t, old)
            if node >= 0:
                action = 0 if dy == -1 else 1 if dy == 1 else 2 if dx == -1 else 3
                counts.reverse_edge[node, action] += 1


def counts_from_encoded(cells, layout):
    """Accumulate encoded (scenario, time, human) forecasts one scenario at a time.

    Inputs may contain arbitrary human jumps; only cardinal reverse transitions
    create head-on counts. Human columns keep stable identity. Zero humans are
    supported, and only a scenario-sized conversion buffer is ever needed.
    """
    before = time.perf_counter()
    layout.validate()
    encoded = np.asarray(cells)
    if (encoded.ndim != 3 or not encoded.shape[0] or not encoded.shape[1]
            or not np.issubdtype(encoded.dtype, np.integer)):
        raise ValueError('Expected integer encoded cells shaped (scenario, time, human)')
    scenarios, frames, humans = encoded.shape
    if layout.horizon >= frames:
        raise ValueError('Requested horizon exceeds the forecasts')
    if max(scenarios, frames, humans) >= np.iinfo(np.int32).max:
        raise ValueError('Forecast dimensions exceed the supported integer range')
    if scenarios * humans * max(layout.horizon, 1) >= np.iinfo(np.int64).max // 4:
        raise ValueError('Event count exceeds the supported integer range')
    counts = CompactCounts(np.zeros(layout.n_states, dtype=np.int64),
                           np.zeros((layout.n_states, 4), dtype=np.int64),
                           scenarios, layout, 0.0)
    library = load_kernel()
    for scenario in encoded:
        if np.any(scenario < 0) or np.any(scenario >= layout.width * layout.height):
            raise ValueError('Encoded cells must be in-bounds integers')
        if library is not None:
            chunk = np.ascontiguousarray(scenario, dtype=np.int32)
            status = library.compact_count_encoded(
                1, frames, humans, layout.width, layout.horizon, layout.stride,
                chunk, layout.distance_start, layout.distance_goal, layout.offsets,
                counts.vertex, counts.reverse_edge)
            if status:
                raise RuntimeError(f'Native compact histogram failed: {status}')
        else:
            for t in range(layout.horizon + 1):
                _count_frame(t, scenario[max(t - 1, 0)], scenario[t], counts)
    counts.build_seconds = time.perf_counter() - before
    return counts


def _python_plan(counts):
    layout = counts.layout
    cells = layout.width * layout.height
    infinity = np.iinfo(np.int64).max // 4
    previous = np.full(cells, infinity, dtype=np.int64)
    previous[layout.source] = 0
    parents = np.full(layout.n_states, 255, dtype=np.uint8)
    best_cost, best_time = int(infinity), None
    moves = MOVES if layout.allow_wait else MOVES[:4]
    for t in range(1, layout.horizon + 1):
        current = np.full(cells, infinity, dtype=np.int64)
        for destination in range(cells):
            node = layout.index(t, destination)
            if node < 0:
                continue
            x, y = destination % layout.width, destination // layout.width
            for action, (dx, dy) in enumerate(moves):
                sx, sy = x - dx, y - dy
                if not (0 <= sx < layout.width and 0 <= sy < layout.height):
                    continue
                source = sy * layout.width + sx
                if source == layout.target or previous[source] >= infinity:
                    continue
                value = int(previous[source]) + int(counts.vertex[node])
                if action < 4:
                    value += int(counts.reverse_edge[node, action])
                if value < current[destination]:
                    current[destination] = value
                    parents[node] = action
        if current[layout.target] < best_cost:
            best_cost, best_time = int(current[layout.target]), t
        current[layout.target] = infinity
        previous = current
    if best_time is None:
        raise ValueError('No route reaches the goal within the prediction horizon')
    path = [layout.target]
    for t in range(best_time, 0, -1):
        node = layout.index(t, path[-1])
        action = int(parents[node])
        if action >= len(moves):
            raise AssertionError('Broken compact predecessor')
        dx, dy = moves[action]
        path.append(path[-1] - dy * layout.width - dx)
    path.reverse()
    if path[0] != layout.source:
        raise AssertionError('Reconstructed route has wrong start')
    return path, best_cost


def plan_from_compact_counts(counts):
    """Match dense integer costs, terminal-goal behavior and deterministic ties."""
    before = time.perf_counter()
    layout = counts.layout
    layout.validate()
    _integer(counts.n_scenarios, 'n_scenarios', 1)
    if (counts.vertex.shape != (layout.n_states,) or
            counts.reverse_edge.shape != (layout.n_states, 4) or
            counts.vertex.dtype != np.int64 or counts.reverse_edge.dtype != np.int64
            or not counts.vertex.flags.c_contiguous
            or not counts.reverse_edge.flags.c_contiguous):
        raise ValueError('Compact counts require contiguous int64 arrays matching the layout')
    if counts.vertex.min(initial=0) < 0 or counts.reverse_edge.min(initial=0) < 0:
        raise ValueError('Compact event counts must be nonnegative')
    largest_step = (int(counts.vertex.max(initial=0)) +
                    int(counts.reverse_edge.max(initial=0)))
    if largest_step * layout.horizon >= np.iinfo(np.int64).max // 4:
        raise ValueError('Event count exceeds the supported integer range')
    if layout.source == layout.target:
        cells, total = [layout.source], 0
    else:
        library = load_kernel()
        if library is None:
            cells, total = _python_plan(counts)
        else:
            output = np.empty(layout.horizon + 1, dtype=np.int32)
            stats = np.empty(2, dtype=np.int64)
            status = library.compact_plan(
                layout.width, layout.height, layout.horizon, layout.source,
                layout.target, layout.stride, layout.distance_start,
                layout.distance_goal, layout.offsets, counts.vertex,
                counts.reverse_edge, output, stats)
            if status == 1:
                raise ValueError('No route reaches the goal within the prediction horizon')
            if status == 3:
                raise MemoryError('Native compact planner could not allocate its state arrays')
            if status:
                raise RuntimeError(f'Native compact planner failed: {status}')
            steps, total = map(int, stats)
            cells = output[:steps + 1]
    path = [(int(cell % layout.width), int(cell // layout.width)) for cell in cells]
    return {'path': path, 'steps': len(path) - 1,
            'forecast_total_conflicts': total,
            'forecast_expected_conflicts': total / counts.n_scenarios,
            'allow_wait': layout.allow_wait,
            'histogram_seconds': counts.build_seconds,
            'dp_seconds': time.perf_counter() - before,
            'layout_seconds': layout.build_seconds,
            'compact_states': layout.n_states,
            'count_bytes': counts.nbytes, 'layout_bytes': layout.nbytes,
            'parent_bytes': layout.n_states if layout.source != layout.target else 0,
            'dp_working_bytes': 16 * layout.width * layout.height if layout.source != layout.target else 0}
