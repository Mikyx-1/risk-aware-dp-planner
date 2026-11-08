"""Descriptive exact-solver stress study on independently generated larger maps.

Run ``PYTHONPATH=src:. python -m comparison_workflow.revision_scaling --output
manuscript/data/revision_scaling`` from the repository root. Each method runs
in a fresh exec process, including identical deterministic reset forecasting.
The reported RSS is the absolute address-space high-water from Linux VmHWM,
which resets at exec; getrusage ru_maxrss can inherit a parent's old peak.
No high-water marks are subtracted. Timers exclude native preparation and include
model construction, reset forecasts, coordinate conversion and route selection.
This is a computational study (one layout per family/side), not a population
generalization experiment or a realized collision-free-success comparison.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from .core import Problem, derived_seed


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ('random', 'rooms', 'warehouse')
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))


def current_mm_peak_rss_kib():
    """Linux current address-space RSS peak, excluding inherited pre-exec peaks."""
    try:
        status = Path('/proc/self/status').read_text()
    except OSError as exc:
        raise RuntimeError('This memory study requires Linux /proc/self/status VmHWM') from exc
    for line in status.splitlines():
        if line.startswith('VmHWM:'):
            return int(line.split()[1])
    raise RuntimeError('Linux VmHWM was unavailable')


def make_problem(family, side, slack, scenarios, *, density=.01, seed=20261108):
    """Fresh geometry per family/side, human count proportional to free area."""
    if family not in FAMILIES or side < 8 or slack < 0 or scenarios < 1 or not 0 < density < .25:
        raise ValueError('Invalid family, side, slack, scenarios, or density')
    rng = np.random.default_rng(derived_seed(seed, f'{family}:{side}'))
    obstacles = set()
    if family == 'random':
        obstacles = {(x, y) for y in range(1, side - 1) for x in range(1, side - 1)
                     if rng.random() < .20}
    elif family == 'warehouse':
        for x in range(3, side - 2, 4):
            y = int(rng.integers(2, 5))
            while y < side - 2:
                length = int(rng.integers(2, 7))
                obstacles.update((xx, yy) for xx in (x, x + 1)
                                 for yy in range(y, min(y + length, side - 1)))
                y += length + int(rng.integers(2, 5))
    else:
        xs = [0] + list(range(6, side - 2, 7)) + [side - 1]
        ys = [0] + list(range(6, side - 2, 7)) + [side - 1]
        for x in xs[1:-1]:
            for low, high in zip(ys, ys[1:]):
                door = int(rng.integers(low + 1, high))
                obstacles.update((x, y) for y in range(low, high + 1) if y != door)
        for y in ys[1:-1]:
            for low, high in zip(xs, xs[1:]):
                door = int(rng.integers(low + 1, high))
                obstacles.update((x, y) for x in range(low, high + 1) if x != door)
    # The perimeter guarantees endpoint connectivity, not a scaled base map.
    obstacles = {(x, y) for x, y in obstacles if 0 < x < side - 1 and 0 < y < side - 1}
    start, goal = (0, 0), (side - 1, side - 1)
    reachable, pending = {start}, deque([start])
    while pending:
        x, y = pending.popleft()
        for dx, dy in MOVES:
            cell = x + dx, y + dy
            if (0 <= cell[0] < side and 0 <= cell[1] < side
                    and cell not in obstacles and cell not in reachable):
                reachable.add(cell)
                pending.append(cell)
    obstacles = {(x, y) for y in range(side) for x in range(side)} - reachable
    distances, pending = {start: 0}, deque([start])
    while pending:
        x, y = pending.popleft()
        for dx, dy in MOVES:
            cell = x + dx, y + dy
            if cell in reachable and cell not in distances:
                distances[cell] = distances[(x, y)] + 1
                pending.append(cell)
    cells = sorted(reachable - {start, goal})
    count = max(2, int(round(density * len(reachable))))
    starts = tuple(cells[i] for i in rng.choice(len(cells), count, replace=False))
    goals = tuple(cells[i] for i in rng.choice(len(cells), count, replace=False))
    # Initial goals must differ per identity; goal coordinates need not be
    # globally distinct from starts of other humans.
    goals = tuple(cells[(cells.index(g) + 1) % len(cells)] if g == s else g
                  for s, g in zip(starts, goals))
    result = Problem((side, side), frozenset(obstacles), start, goal, starts, goals,
                     horizon=distances[goal] + slack, scenarios=scenarios, episodes=1)
    geometry = json.dumps(sorted(obstacles), separators=(',', ':')).encode()
    return result, {'family': family, 'side': side, 'slack': slack,
                    'scenarios': scenarios, 'humans': count,
                    'traversable_area': len(reachable), 'human_density': count / len(reachable),
                    'shortest_distance': distances[goal], 'horizon': result.horizon,
                    'geometry_sha256': hashlib.sha256(geometry).hexdigest()}


def measure(spec, method):
    """Worker entry point; runs one complete measured pipeline in fresh process."""
    from ._support.forecast_fast import FastJointHumanForecaster
    from .exact_reference import solve
    from risk_aware_dp._sparse import load_kernel
    from risk_aware_dp.planning import time_expanded_plan
    if method not in ('dp', 'dijkstra'):
        raise ValueError('Unknown exact solver')
    # Identical imports/native preparation for both methods, outside timers.
    native = load_kernel()
    if native is None:
        raise RuntimeError('Scaling study requires the declared native DP backend')
    problem, metadata = make_problem(**spec)
    baseline_rss = current_mm_peak_rss_kib()
    started = time.perf_counter()
    model = FastJointHumanForecaster(problem.shape, problem.obstacles,
                                     problem.human_starts, problem.human_goals)
    forecast_seed = derived_seed(spec.get('seed', 20261108),
                                 f'scaling:{metadata["family"]}:{metadata["side"]}')
    # Independent fresh backtracking and ordering for every scenario; larger
    # M and T use the same deterministic stream seed, without independence claims.
    batch = model.simulate(problem.scenarios, problem.horizon, seed=forecast_seed)
    forecasts = np.ascontiguousarray(batch.coordinates().transpose(0, 2, 1, 3))
    forecast_seconds = time.perf_counter() - started
    selection_started = time.perf_counter()
    if method == 'dp':
        result = time_expanded_plan(forecasts, problem.start, problem.goal,
                                    problem.shape, problem.allowed_states,
                                    False, problem.horizon)
        retained = result['sparse_states']
        expanded = None
    else:
        result = solve(problem, forecasts)
        retained, expanded = result['retained_states'], result['expanded_states']
    selection_seconds = time.perf_counter() - selection_started
    pipeline_seconds = time.perf_counter() - started
    peak_rss = current_mm_peak_rss_kib()
    inherited_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path = np.asarray(result['path'])
    prefix = forecasts[:, :, :len(path)]
    vertex = np.all(prefix[:, :, 1:] == path[None, None, 1:], axis=-1)
    swap = (np.all(prefix[:, :, 1:] == path[None, None, :-1], axis=-1)
            & np.all(prefix[:, :, :-1] == path[None, None, 1:], axis=-1))
    direct_count = int(np.count_nonzero(vertex | swap))
    if direct_count != result['forecast_total_conflicts']:
        raise AssertionError('Returned exact objective does not match direct trajectory score')
    return {**metadata, 'method': method,
            'forecast_total_conflicts': int(result['forecast_total_conflicts']),
            'steps': int(result['steps']), 'retained_states': int(retained),
            'forecast_input_bytes': int(forecasts.nbytes),
            'expanded_states': expanded, 'forecast_seconds': forecast_seconds,
            'selection_seconds': selection_seconds, 'pipeline_seconds': pipeline_seconds,
            'baseline_peak_rss_mib': baseline_rss / 1024,
            'peak_process_rss_mib': peak_rss / 1024,
            'diagnostic_ru_maxrss_mib': inherited_rss / 1024,
            'forecast_sha256': hashlib.sha256(forecasts.tobytes()).hexdigest(),
            'path': result['path']}


def run(output, *, sides=(24, 48, 72), slacks=(2, 8, 24), scenarios=(64, 256),
        families=FAMILIES, density=.01, seed=20261108):
    output = Path(output)
    if output.with_suffix('.json').exists() or output.with_suffix('.csv').exists():
        raise FileExistsError('Choose a new output prefix; existing results are preserved')
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for family in families:
        for side in sides:
            for slack in slacks:
                for count in scenarios:
                    spec = dict(family=family, side=side, slack=slack, scenarios=count,
                                density=density, seed=seed)
                    case = []
                    # Alternate order to reduce systematic warm-machine effects.
                    order = ('dp', 'dijkstra') if (len(rows) // 2) % 2 == 0 else ('dijkstra', 'dp')
                    for method in order:
                        command = [sys.executable, '-m', 'comparison_workflow.revision_scaling',
                                   '--worker', method, '--spec', json.dumps(spec)]
                        completed = subprocess.run(command, cwd=ROOT, check=True,
                                                   capture_output=True, text=True)
                        result = json.loads(completed.stdout)
                        rows.append(result)
                        case.append(result)
                    if ((case[0]['forecast_total_conflicts'], case[0]['steps'], case[0]['forecast_sha256'])
                            != (case[1]['forecast_total_conflicts'], case[1]['steps'], case[1]['forecast_sha256'])):
                        raise AssertionError('Exact solvers disagree or received different forecasts')
                    print(f'{family} side={side} slack={slack} M={count}: exact agreement', flush=True)
    source_files = [Path(__file__), ROOT / 'comparison_workflow/exact_reference.py',
                    ROOT / 'comparison_workflow/_support/forecast_fast.py',
                    ROOT / 'src/risk_aware_dp/_sparse.py', ROOT / 'src/risk_aware_dp/sparse_kernel.cpp',
                    ROOT / 'src/risk_aware_dp/compact_kernel.cpp', ROOT / 'src/risk_aware_dp/compact_layout.hpp']
    manifest = {
        'protocol': 'independent_geometry_reset_forecast_exact_scaling_v1',
        'seed': seed, 'sides': list(sides), 'slacks': list(slacks),
        'scenarios': list(scenarios), 'families': list(families), 'density_target': density,
        'conditions': len(rows) // 2, 'method_runs': len(rows),
        'timing_repetitions_per_condition_method': 1,
        'method_order': 'Alternating DP-first and Dijkstra-first across conditions',
        'exact_agreement_conditions': len(rows) // 2,
        'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_files},
        'runtime_scope': 'Measured model construction + reset simulation + xy conversion + selection; excludes imports/native preparation and verification/hash work',
        'memory_scope': 'Linux /proc/self/status VmHWM: absolute peak fresh-exec worker address-space RSS through selection, including interpreter, imports, model, forecasts and solver; no subtraction. getrusage ru_maxrss retained only as diagnostic because its high-water may inherit parent pre-exec memory',
        'state_definitions': {'dp': 'Native feasible cell-time layout states',
                              'dijkstra': 'Unique discovered cell-time labels; not the same retention definition'},
        'limitations': ['One map/robot pair/human layout per family/side; no inferential intervals',
                       'Synthetic reset motion; no recorded trajectories or human reaction',
                       'Boundary endpoints and cleared perimeter permit shortest perimeter routes',
                       'Python Dijkstra versus native C++ DP confounds implementation language and algorithm',
                       'Computational stress test only; no realized-success or asymptotic scaling claim'],
    }
    output.with_suffix('.json').write_text(json.dumps({'manifest': manifest, 'records': rows}, indent=2) + '\n')
    fields = [key for key in rows[0] if key != 'path']
    with output.with_suffix('.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--sides', type=int, nargs='+', default=[24, 48, 72])
    parser.add_argument('--slacks', type=int, nargs='+', default=[2, 8, 24])
    parser.add_argument('--scenarios', type=int, nargs='+', default=[64, 256])
    parser.add_argument('--families', choices=FAMILIES, nargs='+', default=FAMILIES)
    parser.add_argument('--density', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=20261108)
    parser.add_argument('--worker', choices=('dp', 'dijkstra'), help=argparse.SUPPRESS)
    parser.add_argument('--spec', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure(json.loads(args.spec), args.worker)))
    elif args.output:
        run(args.output, sides=args.sides, slacks=args.slacks, scenarios=args.scenarios,
            families=args.families, density=args.density, seed=args.seed)
    else:
        parser.error('--output is required')


if __name__ == '__main__':
    main()
