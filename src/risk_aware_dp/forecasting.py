"""Native goal-biased joint human-motion forecasting.

The sequential model retains backtracking state and priority order between
forecast scenarios, preserving the validated forecasting method.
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
        grid = np.arange(self.grid_size + 1)
        gx, gy = self.human_goals.T
        self.distance = np.abs(gx[:, None] - grid[None, :] % self.width) + np.abs(gy[:, None] - grid[None, :] // self.width)

    def _encode(self, coordinates: np.ndarray) -> np.ndarray:
        if np.any(coordinates[:, 0] < 0) or np.any(coordinates[:, 0] >= self.width) or np.any(coordinates[:, 1] < 0) or np.any(coordinates[:, 1] >= self.height):
            raise ValueError('Coordinate outside grid.')
        return (coordinates[:, 1] * self.width + coordinates[:, 0]).astype(np.int32)

def load_kernel():
    global _FUNCTION, _BUILD_SECONDS
    if _FUNCTION is not None:
        return (_FUNCTION, _BUILD_SECONDS)
    source = HERE / 'human_motion.cpp'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    destination = Path(tempfile.gettempdir()) / f'risk_aware_dp_forecast_{digest}.so'
    before = time.perf_counter()
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix='risk_aware_dp_compile_') as folder:
            output = Path(folder) / 'kernel.so'
            subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-ffp-contract=off', str(source), '-o', str(output)], check=True, capture_output=True, text=True)
            output.replace(destination)
    _BUILD_SECONDS = time.perf_counter() - before
    library = ctypes.CDLL(str(destination))
    function = library.simulate_literal
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    function.argtypes = [ctypes.c_int] * 5 + [i32, i32, f64, i32, i32, i32, i32, f64, ctypes.c_int64, i32, i32, i32, ctypes.POINTER(ctypes.c_int64)]
    function.restype = ctypes.c_int
    function._library = library
    _FUNCTION = function
    return (function, _BUILD_SECONDS)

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

    def simulate(self, scenarios=2000, steps=80, *, rng=random, initial_back_points=None, initial_order=None, human_ids=None):
        """Generate sequential joint forecasts with reproducible carryover.

        `rng` can be Python's global random module or a random.Random object.
        Its state afterward reflects only consumed stochastic choices;
        preprocessing generates a maximum-size uniform tape and then
        rewinds/advances to the actual consumed prefix. NumPy RNG is untouched.
        """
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
        function, _ = load_kernel()
        back = np.ascontiguousarray(back)
        order = np.ascontiguousarray(order)
        factors = np.full(self.humans, self.factor, dtype=np.float64)
        cells = np.empty((scenarios, steps + 1, self.humans), dtype=np.int32)
        orders = np.empty_like(cells)
        back_after = np.empty((scenarios, self.humans), dtype=np.int32)
        uniform_count = scenarios * steps * self.humans
        saved = rng.getstate()
        draw = rng.random
        before = time.perf_counter()
        uniforms = np.fromiter((draw() for _ in range(uniform_count)), dtype=np.float64, count=uniform_count)
        uniform_seconds = time.perf_counter() - before
        consumed = ctypes.c_int64(0)
        before = time.perf_counter()
        status = function(scenarios, steps, self.humans, self.grid_size, self.width, self.starts, self.goals, factors, self.neighbors, np.ascontiguousarray(self.degree, dtype=np.int32), back, order, uniforms, uniform_count, cells, orders, back_after, ctypes.byref(consumed))
        kernel_seconds = time.perf_counter() - before
        if status:
            rng.setstate(saved)
            raise RuntimeError(f'Native human forecast failed, status {status}')
        before = time.perf_counter()
        if consumed.value != uniform_count:
            rng.setstate(saved)
            for _ in range(consumed.value):
                draw()
        restore_seconds = time.perf_counter() - before
        return HumanForecast(cells, orders, back_after, self.width, self.height, self.goals.copy(), tuple(range(self.humans)) if human_ids is None else tuple(human_ids), consumed.value, kernel_seconds, uniform_seconds, restore_seconds)
