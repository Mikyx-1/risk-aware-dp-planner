"""Public planner contract, input validation and private RNG isolation."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import numbers
from pathlib import Path
import random
import sys
import time
import numpy as np


@dataclass(frozen=True)
class Problem:
    shape: tuple[int, int]
    obstacles: frozenset[tuple[int, int]]
    start: tuple[int, int]
    goal: tuple[int, int]
    human_starts: tuple[tuple[int, int], ...]
    human_goals: tuple[tuple[int, int], ...]
    horizon: int = 80
    scenarios: int = 2000
    episodes: int = 4000
    human_factor: float = .1

    def __post_init__(self):
        for name in ('shape', 'start', 'goal'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, 'obstacles', frozenset(map(tuple, self.obstacles)))
        for name in ('human_starts', 'human_goals'):
            object.__setattr__(self, name, tuple(map(tuple, getattr(self, name))))
        if len(self.shape) != 2 or min(self.shape) < 1 or self.horizon < 1:
            raise ValueError('A positive grid and horizon are required')
        if not self.human_starts or len(self.human_starts) != len(self.human_goals):
            raise ValueError('Human starts and goals must have the same nonzero count')

    @property
    def allowed_states(self):
        return frozenset((x, y) for y in range(self.shape[0])
                         for x in range(self.shape[1]) if (x, y) not in self.obstacles)

    def baseline_config(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def derived_seed(seed, name):
    return int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:4], 'big')


@contextmanager
def isolated_rng(seed):
    """Seed private legacy RNGs, then restore source RNGs even on failure."""
    py, numpy = random.getstate(), np.random.get_state()
    try:
        random.seed(int(seed))
        np.random.seed(int(seed) % 2**32)
        yield random.Random(int(seed))
    finally:
        random.setstate(py)
        np.random.set_state(numpy)


def load_planner(spec):
    """Load file.py:function or package.module:function without RNG side effects."""
    if spec == 'dp':
        return default_planner
    module_name, separator, function = spec.rpartition(':')
    if not separator or not module_name or not function:
        raise ValueError('Use --algorithm path/to/file.py:plan or package.module:plan')
    with isolated_rng(derived_seed(0, 'planner-import')):
        path = Path(module_name).expanduser()
        if path.suffix == '.py' or path.is_file():
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            name = '_comparison_planner_' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
            descriptor = importlib.util.spec_from_file_location(name, path)
            if descriptor is None or descriptor.loader is None:
                raise ImportError(f'Cannot load planner: {path}')
            module = importlib.util.module_from_spec(descriptor)
            sys.modules[name] = module
            if str(path.parent) not in sys.path:
                sys.path.insert(0, str(path.parent))
            try:
                descriptor.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name, None)
                raise
        else:
            module = importlib.import_module(module_name)
        planner = getattr(module, function)
    if not callable(planner):
        raise TypeError('The algorithm entry point must be callable')
    return planner


def validate_path(path, problem, *, allow_incomplete=False):
    """Reject invalid geometry; optionally retain honest task-failure routes."""
    if path is None:
        if allow_incomplete:
            return [tuple(problem.start)]
        raise ValueError('Planner returned no path')
    if isinstance(path, (str, bytes)):
        raise ValueError('Path must be a sequence of integer (x,y) coordinates')
    points = []
    for point in path:
        if not hasattr(point, '__len__') or len(point) != 2:
            raise ValueError('Each path coordinate must have two integers')
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Integral) for v in point):
            raise ValueError('Path coordinates must be integers')
        points.append(tuple(map(int, point)))
    if not points or points[0] != tuple(problem.start):
        raise ValueError('Path must begin at the robot start')
    for x, y in points:
        if not (0 <= x < problem.shape[1] and 0 <= y < problem.shape[0]) or (x, y) in problem.obstacles:
            raise ValueError('Path enters an obstacle or leaves the grid')
    if any(abs(a[0]-b[0])+abs(a[1]-b[1]) != 1 for a, b in zip(points, points[1:])):
        raise ValueError('Only four cardinal moves are allowed; waiting is disabled')
    if tuple(problem.goal) in points[:-1]:
        raise ValueError('The goal is terminal; the robot cannot leave it')
    if not allow_incomplete and (points[-1] != tuple(problem.goal) or len(points)-1 > problem.horizon):
        raise ValueError('Path must reach the goal within the deadline')
    return points


def normalize_result(result, problem):
    raw = result.get('path') if isinstance(result, dict) else result
    if isinstance(result, dict) and 'path' not in result:
        raise ValueError('A planner result dictionary must contain path')
    if raw is not None and not isinstance(raw, (str, bytes)) and hasattr(raw, '__len__') and len(raw) == 0:
        raw = None
    path = validate_path(raw, problem, allow_incomplete=True)
    status = 'no_path' if raw is None else ('over_budget' if len(path)-1 > problem.horizon
        else ('planned' if path[-1] == tuple(problem.goal) else 'incomplete_path'))
    return {'path': path[:problem.horizon+1], 'planned_steps': len(path)-1,
            'status': status, 'reached_goal': path[min(len(path)-1, problem.horizon)] == tuple(problem.goal)}


def call_planner(planner, problem, forecasts, seed):
    """Run only on forecast copies and private RNGs; no execution input exists."""
    supplied = None if forecasts is None else np.array(forecasts, copy=True)
    if supplied is not None:
        supplied.setflags(write=False)
    with isolated_rng(seed) as rng:
        before, cpu = time.perf_counter(), time.process_time()
        result = planner(problem, supplied, rng)
        wall, cpu = time.perf_counter()-before, time.process_time()-cpu
    return {**normalize_result(result, problem), 'selection_wall_seconds': wall,
            'selection_cpu_seconds': cpu}


def prepare_default_planner():
    """Import and prepare the optional DP backend before benchmark timing."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from risk_aware_dp._sparse import load_kernel
    return load_kernel()  # None keeps the dense reference fallback available.


def default_planner(problem, forecasts, rng):
    """The current shipped improvement; replace with any callable of this shape."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'src'))
    from risk_aware_dp import time_expanded_plan
    return time_expanded_plan(forecasts, problem.start, problem.goal, problem.shape,
        allowed_states=problem.allowed_states, allow_wait=False, horizon=problem.horizon)


default_planner.comparison_files = tuple(
    Path(__file__).resolve().parents[1]/'src'/'risk_aware_dp'/name
    for name in ('_sparse.py', 'sparse_kernel.cpp', 'compact_kernel.cpp', 'compact_layout.hpp'))
