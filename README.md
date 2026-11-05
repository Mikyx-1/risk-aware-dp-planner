# Risk-aware DP planner

A standalone CPU planner combining stochastic human-motion forecasts with
time-expanded dynamic programming. The planner searches feasible grid routes
and minimizes the expected number of same-cell and head-on edge-collision
events in the forecasts. Equal-risk routes prefer earlier arrival.

## Install

Requirements: Python 3.10+, NumPy, and `g++` with C++17 support. The native
forecaster compiles on first use and caches its shared library in the system
temporary directory. The current native build is tested on Linux.

```sh
python -m pip install .
```

## Use

```python
from risk_aware_dp import plan

result = plan(
    shape=(5, 7),                 # height, width
    obstacles={(3, 1), (3, 3)},
    start=(0, 2),                 # x, y
    goal=(6, 2),
    human_starts=[(6, 2)],
    human_goals=[(0, 2)],
    scenarios=2000,
    horizon=10,
    seed=7,
)

print(result["path"])
print(result["forecast_expected_conflicts"])
```

Run the synthetic example with `python examples/basic.py` after installation.

For existing human forecasts, use `time_expanded_plan` directly. Its input
array has shape `(scenarios, humans, time_including_zero, 2)` and retains each
human's identity throughout a trajectory. Coordinates are `(x, y)`.

```python
from risk_aware_dp import time_expanded_plan

result = time_expanded_plan(
    human_forecasts,
    start=(0, 2),
    goal=(6, 2),
    shape=(5, 7),
    allowed_states=traversable_cells,
    allow_wait=False,
    horizon=10,
)
```

`forecast_counts` and `plan_from_counts` allow repeated planning from the same
event histograms. `HumanForecaster` exposes the standalone native simulator.

## Method

1. Generate goal-biased joint human trajectories with a native C++ kernel.
2. Count future vertex occupancy and same-human reverse-edge transitions.
3. Search `(cell, time)` states using dynamic programming and integer event
   counts. Goal arrival is terminal; time-zero collisions are excluded.

The kernel generates Python-compatible MT19937 random values on demand and
returns the exact consumed RNG state. Event histograms are built directly
from encoded grid cells, avoiding an intermediate coordinate-array expansion.

The default robot action set is up, down, left and right. Waiting is optional.
Routes are fixed before execution. The objective is expected collision-event
count; whole-route collision probability is a separate quantity.

The forecasting model preserves its sequential scenario behavior: human
positions restart for each scenario, while backtracking state and priority
order carry over. This is the forecasting behavior used with this planner.
The convenience API uses a private seeded RNG.

The human-motion rules follow Long et al.,
[Human-Risk-Aware Safe Path Planning Based on Reinforcement Learning for Autonomous Mobile Robots](https://doi.org/10.3390/s25237211).
This repository contains the standalone improvement implementation and
synthetic correctness tests.

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests check exhaustive small-grid optimality, vertex and edge events,
terminal goals, deadlines, forecast reproducibility and the integrated API.

## Compare a new algorithm with the paper

From a repository checkout, run the current DP or supply a planner function:

```sh
python compare.py --smoke
python compare.py --algorithm my_algorithm.py:plan --rounds 100
```

The workflow compares A*, MDP, RRT and MPRL across K=2,4,6,8,10 and writes
paired CSV/Markdown reports. Pinned author sources are fetched into the ignored
`.comparison_sources/` cache; baseline code, maps and results are not included
in this repository. Reusable quality caches avoid repeating expensive baseline
training. Use `--no-cache --workers 1` for fresh sequential timing measurements.

See [the workflow guide](COMPARISON_WORKFLOW.md) and
[planner interface example](comparison_workflow/example_algorithm.py).

```sh
python -m unittest discover -s comparison_workflow/tests -v
```
