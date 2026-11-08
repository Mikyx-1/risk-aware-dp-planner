"""Native goal-biased joint human-motion forecasting.

The default sequential model retains backtracking state and priority order
between forecast scenarios. Explicit reset mode restores the default hidden
state for every scenario while retaining the same human transition rules.
"""
from __future__ import annotations
import ctypes
from dataclasses import dataclass
import hashlib
import math
import operator
from pathlib import Path
import random
import subprocess
import tempfile
import time
from typing import Iterable
import numpy as np
HERE = Path(__file__).resolve().parent
_FUNCTION = None
_COUNT_FUNCTION = None
_BUILD_SECONDS = None


def _integer(value, name, minimum=0):
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer') from exc
    if result < minimum or result > np.iinfo(np.int32).max:
        raise ValueError(f'{name} is outside the supported integer range')
    return result


def _coordinate(point, width, height, name):
    try:
        x, y = point
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be an (x, y) pair') from exc
    x, y = _integer(x, name), _integer(y, name)
    if x >= width or y >= height:
        raise ValueError(f'{name} is outside the grid')
    return x, y

@dataclass
class ForecastBatch:
    """Encoded forecasts; cells and order have shape (scenario, time, human)."""
    cells: np.ndarray
    order: np.ndarray
    final_back_points: np.ndarray
    width: int
    height: int

    def coordinates(self) -> np.ndarray:
        return np.stack((self.cells % self.width, self.cells // self.width), axis=-1)

    def event_counts(self):
        """Build vertex/head-on histograms without expanding encoded cells to xy."""
        return _forecast_counts_encoded(self.cells, (self.height, self.width))


def _forecast_counts_encoded(cells, shape):
    """Count stable-ID events from arrays shaped (scenario, time, human)."""
    from .planning import ForecastCounts

    before = time.perf_counter()
    try:
        height, width = shape
    except (TypeError, ValueError) as exc:
        raise ValueError('shape must be (height, width)') from exc
    height = _integer(height, 'height', minimum=1)
    width = _integer(width, 'width', minimum=1)
    n_cells = height * width
    if n_cells >= np.iinfo(np.int32).max:
        raise ValueError('Grid exceeds the native cell-index range')
    encoded = np.asarray(cells)
    if encoded.ndim != 3 or not all(encoded.shape):
        raise ValueError('Expected nonempty scenario, time, human encoded cells')
    if (not np.issubdtype(encoded.dtype, np.integer)
            or np.any(encoded < 0) or np.any(encoded >= n_cells)):
        raise ValueError('Encoded cells must be in-bounds integers')
    encoded = encoded.astype(np.int32, copy=False)
    scenarios, times, _ = encoded.shape
    timed = np.arange(times, dtype=np.int64)[None, :, None]
    vertex = np.bincount((timed * n_cells + encoded).ravel(),
                         minlength=times * n_cells).reshape(times, n_cells)
    previous, after = encoded[:, :-1, :], encoded[:, 1:, :]
    dx = previous % width - after % width
    dy = previous // width - after // width
    cardinal = np.abs(dx) + np.abs(dy) == 1
    action = np.select((dy == -1, dy == 1, dx == -1, dx == 1),
                       (0, 1, 2, 3), default=0)
    index = (timed[:, 1:, :] * n_cells + after) * 4 + action
    reverse_edge = np.bincount(index[cardinal], minlength=times * n_cells * 4)
    reverse_edge = reverse_edge.reshape(times, n_cells, 4)
    return ForecastCounts(vertex, reverse_edge, scenarios, width, height,
                          time.perf_counter() - before)


def _mt_state(rng):
    """Read standard Python MT19937 state without consuming random values."""
    try:
        saved = rng.getstate()
    except (AttributeError, NotImplementedError) as exc:
        raise ValueError('rng must expose Python MT19937 state') from exc
    if (not isinstance(saved, tuple) or len(saved) != 3 or saved[0] != 3
            or not isinstance(saved[1], tuple) or len(saved[1]) != 625):
        raise ValueError('rng must expose Python MT19937 state version 3')
    try:
        words = tuple(operator.index(value) for value in saved[1])
    except TypeError as exc:
        raise ValueError('MT19937 state entries must be integers') from exc
    if any(value < 0 or value > 0xffffffff for value in words[:624]):
        raise ValueError('MT19937 words must be unsigned 32-bit integers')
    if not 0 <= words[624] <= 624:
        raise ValueError('MT19937 state index is outside its supported range')
    return saved, np.asarray(words, dtype=np.uint32)

class _GridHumanModel:

    def __init__(self, size: tuple[int, int], obstacles: Iterable[tuple[int, int]], human_starts: Iterable[tuple[int, int]], human_goals: Iterable[tuple[int, int]], factor: float=0.1):
        self.height, self.width = map(int, size)
        self.grid_size = self.width * self.height
        self.human_starts = np.asarray(list(human_starts), dtype=np.int32)
        self.human_goals = np.asarray(list(human_goals), dtype=np.int32)
        if self.human_starts.shape != self.human_goals.shape or self.human_starts.ndim != 2 or self.human_starts.shape[1] != 2:
            raise ValueError('Starts and goals must have matching (human, 2) shapes.')
        self.humans = len(self.human_starts)
        if not self.humans:
            raise ValueError('At least one human is required.')
        if not 0 <= factor <= 0.25:
            raise ValueError('factor must keep all released five-neighbor weights nonnegative.')
        self.factor = float(factor)
        self.legal = np.ones(self.grid_size + 1, dtype=bool)
        self.legal[-1] = False
        for x, y in obstacles:
            self.legal[int(y) * self.width + int(x)] = False
        self.starts = self._encode(self.human_starts)
        self.goals = self._encode(self.human_goals)
        if not np.all(self.legal[self.starts]) or not np.all(self.legal[self.goals]):
            raise ValueError('Human starts and goals must be traversable.')
        self.neighbors = np.full((self.grid_size + 1, 5), self.grid_size, dtype=np.int32)
        for cell in np.flatnonzero(self.legal):
            x, y = (cell % self.width, cell // self.width)
            for action, (dx, dy) in enumerate(((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))):
                nx, ny = (x + dx, y + dy)
                if 0 <= nx < self.width and 0 <= ny < self.height and self.legal[ny * self.width + nx]:
                    self.neighbors[cell, action] = ny * self.width + nx
        self.degree = np.sum(self.neighbors < self.grid_size, axis=1)

    def _encode(self, coordinates: np.ndarray) -> np.ndarray:
        if np.any(coordinates[:, 0] < 0) or np.any(coordinates[:, 0] >= self.width) or np.any(coordinates[:, 1] < 0) or np.any(coordinates[:, 1] >= self.height):
            raise ValueError('Coordinate outside grid.')
        return (coordinates[:, 1] * self.width + coordinates[:, 0]).astype(np.int32)

def load_kernel():
    global _FUNCTION, _BUILD_SECONDS
    if _FUNCTION is not None:
        return (_FUNCTION, _BUILD_SECONDS)
    source = HERE / 'human_motion.cpp'
    digest = hashlib.sha256(source.read_bytes()
                            + (HERE / 'compact_layout.hpp').read_bytes()).hexdigest()[:16]
    destination = Path(tempfile.gettempdir()) / f'risk_aware_dp_forecast_{digest}.so'
    before = time.perf_counter()
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix='risk_aware_dp_compile_') as folder:
            output = Path(folder) / 'kernel.so'
            subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-ffp-contract=off', str(source), '-o', str(output)], check=True, capture_output=True, text=True)
            output.replace(destination)
    _BUILD_SECONDS = time.perf_counter() - before
    library = ctypes.CDLL(str(destination))
    function = library.simulate_mt
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags='C_CONTIGUOUS')
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    function.argtypes = [ctypes.c_int] * 6 + [i32, i32, f64, i32, i32, i32, i32, u32, ctypes.c_int64, i32, i32, i32, ctypes.POINTER(ctypes.c_int64)]
    function.restype = ctypes.c_int
    function._library = library
    _FUNCTION = function
    return (function, _BUILD_SECONDS)


def _load_count_kernel():
    global _COUNT_FUNCTION
    if _COUNT_FUNCTION is None:
        library = load_kernel()[0]._library
        function = library.simulate_counts_mt
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
        u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags='C_CONTIGUOUS')
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        function.argtypes = ([ctypes.c_int] * 6
                             + [i32, i32, f64, i32, i32, i32, i32, u32,
                                ctypes.c_int64, ctypes.c_int, ctypes.c_int,
                                i32, i32, i64, i64, i64, i64, i32, i32,
                                ctypes.POINTER(ctypes.c_int64)])
        function.restype = ctypes.c_int
        function._library = library
        _COUNT_FUNCTION = function
    return _COUNT_FUNCTION

@dataclass
class HumanForecast(ForecastBatch):
    goals: np.ndarray
    human_ids: tuple[int, ...]
    consumed_uniforms: int
    kernel_seconds: float
    uniform_generation_seconds: float
    rng_restore_seconds: float

class HumanForecaster(_GridHumanModel):

    def __init__(self, size, obstacles, human_starts, human_goals, factor=0.1):
        try:
            height, width = size
        except (TypeError, ValueError) as exc:
            raise ValueError('size must be (height, width)') from exc
        height = _integer(height, 'height', minimum=1)
        width = _integer(width, 'width', minimum=1)
        if height * width >= np.iinfo(np.int32).max:
            raise ValueError('Grid exceeds the native cell-index range')
        obstacles = [_coordinate(p, width, height, 'obstacle') for p in obstacles]
        starts = [_coordinate(p, width, height, 'human start') for p in human_starts]
        goals = [_coordinate(p, width, height, 'human goal') for p in human_goals]
        try:
            factor = float(factor)
        except (TypeError, ValueError) as exc:
            raise ValueError('factor must be numeric') from exc
        if not math.isfinite(factor) or not 0 <= factor <= 0.25:
            raise ValueError('factor must be finite and between 0 and 0.25')
        super().__init__((height, width), obstacles, starts, goals, factor)

    def _simulation_inputs(self, scenarios, steps, rng, initial_back_points,
                           initial_order, human_ids):
        """Validate common inputs without consuming or changing the RNG."""
        scenarios = _integer(scenarios, 'scenarios', minimum=1)
        steps = _integer(steps, 'steps')
        if initial_back_points is None:
            back = np.full(self.humans, -1, dtype=np.int32)
        else:
            back = np.asarray([_integer(v, 'back point', minimum=-1)
                               for v in initial_back_points], dtype=np.int32)
        if initial_order is None:
            order = np.arange(self.humans, dtype=np.int32)
        else:
            order = np.asarray([_integer(v, 'human order') for v in initial_order],
                               dtype=np.int32)
        if back.shape != (self.humans,) or order.shape != (self.humans,):
            raise ValueError('Carryover starts from one hidden-state vector')
        valid_back = back >= 0
        if np.any(back[valid_back] >= self.grid_size):
            raise ValueError('Back point is outside the grid')
        if not np.all(self.legal[back[valid_back]]):
            raise ValueError('Back points must be traversable')
        if np.any(np.sort(order) != np.arange(self.humans)):
            raise ValueError('Initial order must permute human columns')
        if human_ids is not None:
            human_ids = tuple(_integer(v, 'human ID') for v in human_ids)
            if len(human_ids) != self.humans or len(set(human_ids)) != self.humans:
                raise ValueError('Human IDs must uniquely identify each human')
        saved, mt_state = _mt_state(rng)
        if scenarios * steps * self.humans >= np.iinfo(np.int64).max // 4:
            raise ValueError('Event count exceeds supported integer range')
        return (scenarios, steps, np.ascontiguousarray(back),
                np.ascontiguousarray(order),
                tuple(range(self.humans)) if human_ids is None else human_ids,
                saved, mt_state)

    def _validate_reset(self, reset_scenarios, back, order):
        if not isinstance(reset_scenarios, (bool, np.bool_)):
            raise ValueError('reset_scenarios must be boolean')
        if reset_scenarios and (np.any(back != -1) or
                                np.any(order != np.arange(self.humans))):
            raise ValueError('Independent reset scenarios require default back points and order')

    def simulate(self, scenarios=2000, steps=80, *, rng=random, initial_back_points=None, initial_order=None, human_ids=None, reset_scenarios=False):
        """Generate sequential joint forecasts with reproducible carryover.

        `rng` uses Python's standard MT19937 random() stream, supplied by the
        global random module or random.Random. The native kernel generates
        choices on demand and hands the exact consumed state back to `rng`.
        The cached Gaussian value and NumPy RNG are untouched.

        ``reset_scenarios=True`` resets backtracking points to -1 and human
        priority to identity at the start of EVERY scenario. This is a
        distinct, explicit independent-world protocol; nondefault initial
        backtracking points or priority are rejected in that mode.
        """
        scenarios, steps, back, order, human_ids, saved, mt_state = self._simulation_inputs(
            scenarios, steps, rng, initial_back_points, initial_order, human_ids)
        self._validate_reset(reset_scenarios, back, order)
        function, _ = load_kernel()
        factors = np.full(self.humans, self.factor, dtype=np.float64)
        cells = np.empty((scenarios, steps + 1, self.humans), dtype=np.int32)
        orders = np.empty_like(cells)
        back_after = np.empty((scenarios, self.humans), dtype=np.int32)
        max_draws = scenarios * steps * self.humans
        consumed = ctypes.c_int64(0)
        before = time.perf_counter()
        status = function(scenarios, steps, self.humans, self.grid_size, self.width, int(reset_scenarios), self.starts, self.goals, factors, self.neighbors, np.ascontiguousarray(self.degree, dtype=np.int32), back, order, mt_state, max_draws, cells, orders, back_after, ctypes.byref(consumed))
        kernel_seconds = time.perf_counter() - before
        if status:
            raise RuntimeError(f'Native human forecast failed, status {status}')
        before = time.perf_counter()
        rng.setstate((saved[0], tuple(map(int, mt_state)), saved[2]))
        restore_seconds = time.perf_counter() - before
        result = HumanForecast(cells, orders, back_after, self.width, self.height, self.goals.copy(), human_ids, consumed.value, kernel_seconds, 0.0, restore_seconds)
        result.reset_scenarios = bool(reset_scenarios)
        return result

    def simulate_counts(self, scenarios=2000, steps=80, *, layout, rng=random,
                        initial_back_points=None, initial_order=None, human_ids=None,
                        reset_scenarios=False, moments=False):
        """Stream the identical forecasts directly into compact event counts.

        ``layout`` is prepared by :func:`risk_aware_dp.prepare_layout`; its
        horizon must equal ``steps``. No trajectories or scenario histories of
        priority/backtracking state are retained. The result's final_order and
        final_back_points vectors allow exact continuation across batches.
        ``build_seconds`` measures the fused forecasting/counting kernel.

        ``reset_scenarios=True`` uses independent reset worlds as documented
        by :meth:`simulate`. With ``moments=True``, ``transition_sumsq`` has
        shape ``(layout.n_states, 4)`` and sums the squares of the TOTAL
        per-scenario vertex-plus-swap event count for each cardinal incoming
        robot action. It includes within-scenario cross-human correlations;
        it is not the sum of squared individual indicators. Waiting moments
        are not represented. No trajectory ensemble is retained.
        """
        from .compact import CompactCounts, CompactLayout

        scenarios, steps, back, order, human_ids, saved, mt_state = self._simulation_inputs(
            scenarios, steps, rng, initial_back_points, initial_order, human_ids)
        self._validate_reset(reset_scenarios, back, order)
        if not isinstance(moments, (bool, np.bool_)):
            raise ValueError('moments must be boolean')
        if moments and scenarios * self.humans ** 2 >= np.iinfo(np.int64).max // 4:
            raise ValueError('Event second moment exceeds the supported integer range')
        if not isinstance(layout, CompactLayout):
            raise ValueError('layout must be prepared by prepare_layout')
        layout.validate()
        if layout.width != self.width or layout.height != self.height:
            raise ValueError('Forecast model and layout must use the same grid shape')
        if layout.horizon != steps:
            raise ValueError('Layout horizon must equal the forecast steps')
        function = _load_count_kernel()
        vertex = np.zeros(layout.n_states, dtype=np.int64)
        edge = np.zeros((layout.n_states, 4), dtype=np.int64)
        transition_sumsq = np.zeros((layout.n_states, 4) if moments else 0,
                                   dtype=np.int64)
        back_after = np.empty(self.humans, dtype=np.int32)
        order_after = np.empty(self.humans, dtype=np.int32)
        factors = np.full(self.humans, self.factor, dtype=np.float64)
        consumed = ctypes.c_int64(0)
        before = time.perf_counter()
        status = function(
            scenarios, steps, self.humans, self.grid_size, self.width,
            int(reset_scenarios),
            self.starts, self.goals, factors, self.neighbors,
            np.ascontiguousarray(self.degree, dtype=np.int32), back, order,
            mt_state, scenarios * steps * self.humans,
            1 if layout.allow_wait else 2, int(moments),
            layout.distance_start, layout.distance_goal, layout.offsets,
            vertex, edge, transition_sumsq, back_after, order_after,
            ctypes.byref(consumed))
        kernel_seconds = time.perf_counter() - before
        if status:
            raise RuntimeError(f'Native human forecast failed, status {status}')
        before = time.perf_counter()
        rng.setstate((saved[0], tuple(map(int, mt_state)), saved[2]))
        restore_seconds = time.perf_counter() - before
        result = CompactCounts(vertex, edge, scenarios, layout, kernel_seconds)
        result.consumed_uniforms = consumed.value
        result.final_back_points = back_after
        result.final_order = order_after
        result.human_ids = human_ids
        result.kernel_seconds = kernel_seconds
        result.rng_restore_seconds = restore_seconds
        result.reset_scenarios = bool(reset_scenarios)
        if moments:
            result.transition_sumsq = transition_sumsq
        return result

    def stream_counts(self, *, layout, rng=random, initial_back_points=None,
                      initial_order=None, human_ids=None, reset_scenarios=False,
                      moments=False):
        """Create a resumable stream of the original sequential forecasts.

        ``draw(n)`` returns counts for the next ``n`` scenarios only. The
        stream carries backtracking state, priority order and the supplied
        RNG across draws; splitting a forecast budget therefore leaves the
        forecast prefix unchanged. Scenarios in this stream are not claimed
        to be independent unless ``reset_scenarios=True``. Reset mode restores
        the default hidden state before EVERY scenario, including batch
        boundaries. ``moments=True`` includes per-transition second moments
        in every returned batch. Do not otherwise consume or mutate ``rng``
        while using the stream.
        """
        return ForecastCountStream(
            self, layout=layout, rng=rng,
            initial_back_points=initial_back_points,
            initial_order=initial_order, human_ids=human_ids,
            reset_scenarios=reset_scenarios, moments=moments)


class ForecastCountStream:
    """Compact-count batches with exact sequential forecast continuation.

    Only one backtracking vector and one priority permutation are retained.
    Returned count arrays belong to the caller and can be accumulated or
    discarded without changing the continuation state.
    """

    def __init__(self, model, *, layout, rng=random, initial_back_points=None,
                 initial_order=None, human_ids=None, reset_scenarios=False,
                 moments=False):
        from .compact import CompactLayout

        if not isinstance(model, HumanForecaster):
            raise ValueError('model must be a HumanForecaster')
        if not isinstance(layout, CompactLayout):
            raise ValueError('layout must be prepared by prepare_layout')
        layout.validate()
        if layout.width != model.width or layout.height != model.height:
            raise ValueError('Forecast model and layout must use the same grid shape')
        # Validate state and RNG without generating forecasts or compiling.
        _, _, back, order, ids, _, _ = model._simulation_inputs(
            1, layout.horizon, rng, initial_back_points, initial_order, human_ids)
        model._validate_reset(reset_scenarios, back, order)
        if not isinstance(moments, (bool, np.bool_)):
            raise ValueError('moments must be boolean')
        self.model = model
        self.layout = layout
        self.rng = rng
        self.human_ids = ids
        self.reset_scenarios = bool(reset_scenarios)
        self.moments = bool(moments)
        self._back_points = back.copy()
        self._order = order.copy()
        self.scenarios_consumed = 0
        self.consumed_uniforms = 0

    @property
    def final_back_points(self):
        """Return a copy of the continuation backtracking state."""
        return self._back_points.copy()

    @property
    def final_order(self):
        """Return a copy of the continuation priority permutation."""
        return self._order.copy()

    def draw(self, scenarios):
        """Generate the next batch without resetting scenario carryover."""
        counts = self.model.simulate_counts(
            scenarios, self.layout.horizon, layout=self.layout, rng=self.rng,
            initial_back_points=None if self.reset_scenarios else self._back_points,
            initial_order=None if self.reset_scenarios else self._order,
            human_ids=self.human_ids, reset_scenarios=self.reset_scenarios,
            moments=self.moments)
        # Keep independent copies so callers may safely reuse batch metadata.
        self._back_points = counts.final_back_points.copy()
        self._order = counts.final_order.copy()
        self.scenarios_consumed += counts.n_scenarios
        self.consumed_uniforms += counts.consumed_uniforms
        return counts
