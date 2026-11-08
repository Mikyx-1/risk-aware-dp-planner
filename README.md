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
dense event histograms. `HumanForecaster` exposes the standalone native simulator.
The convenience `plan` API defaults to `backend="compact"`, which streams
forecasts into compact counts without retaining the trajectory ensemble.
Select `backend="dense"` to reproduce the original pipeline for comparison.

## Method

1. Prepare obstacle-aware distances and a deadline-feasible cell-time layout.
2. Generate goal-biased joint human forecasts with a native C++ kernel,
   accumulating vertex occupancy and same-human reverse-edge counts as it runs.
3. Search `(cell, time)` states using dynamic programming and integer event
   counts. Goal arrival is terminal; time-zero collisions are excluded.

The compact layout assigns cell-time indices using per-cell distance bounds
and prefix offsets. It replaces the dense time-grid lookup and uses one byte
per retained state for traceback, with two rolling cost layers. It preserves
the dense solver's exact route, event count, earliest arrival, and action ties.
The compact API also supports optional waiting and a Python DP fallback.
For supplied forecast arrays, the existing no-wait native backend uses this
same compact representation and recurrence; waiting or an unavailable native
backend retains the dense fallback for that array interface.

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

## Memory use

With deadline slack S and V grid cells, the compact no-wait representation
retains at most `V * (floor(S / 2) + 1)` states. Working memory for the streamed
pipeline is `O(V + K + retained_states)` for K humans, independent of forecast
scenario count. DP currently scans the grid per time layer, so its runtime
remains `O(horizon * V)`.

```sh
python benchmark_memory.py --sizes 20,40,80 --humans 8,32 \
  --scenarios 1000 --seeds 7 --slack 2 --output comparison_runs/memory_benchmark.json
```

The benchmark compares the dense and compact backends in fresh processes,
including model construction, forecasting, counting and planning. It checks
exact paths, arrival times and integer event costs. Output goes to the ignored
`comparison_runs/` directory.

## Adaptive forecast budgets in reset worlds

`adaptive_plan` streams independently reset joint human scenarios and stops at a
scheduled check when its DP certificate bounds expected event-count regret by
`epsilon`, with confidence at least `1 - delta`. Humans and time steps within a
scenario can remain correlated. `fixed_budget_plan` supplies the matching
fixed-budget count-DP baseline using the same seeded forecast prefix.

```python
from risk_aware_dp import adaptive_plan, fixed_budget_plan

task = dict(shape=(5, 7), obstacles={(3, 1), (3, 3)},
            start=(0, 2), goal=(6, 2), human_starts=[(6, 2)],
            human_goals=[(0, 2)], horizon=10, seed=7)
adaptive = adaptive_plan(**task, max_scenarios=16384, min_scenarios=128,
                         epsilon=0.25, delta=0.05)
fixed = fixed_budget_plan(**task, scenarios=16384)
print(adaptive["certified"], adaptive["certificate_gap"],
      adaptive["forecast_scenarios"], adaptive["total_seconds"])
```

The guarantee concerns expected collision-event count under the specified reset
forecast model. Reaching the maximum budget can return `certified=False`; it
does not silently relax the tolerance. The original `plan` API and benchmark
retain their carryover sampling protocol. A population certificate for reset
worlds is not a guarantee for that different protocol or for model mismatch.

The certificate uses simultaneous empirical-Bernstein/KL intervals and a second
DP that cancels transitions shared by the incumbent and a challenger. Lazy
interval refinement (`refinement="lazy"`) avoids evaluating KL inverses outside
the routes needed by the comparison. The default `refinement="full"` evaluates
all intervals and was faster in the small-map benchmark; lazy evaluation is an
experimental comparison rather than a promised speedup.
These oracle and interval-regret principles have established prior art. The
statistical assumptions and certificate construction are described in the
[adaptive planner](src/risk_aware_dp/adaptive.py).
The checks can cost more than they save at small forecast budgets.

```sh
python examples/adaptive.py
python audit_adaptive.py --output comparison_runs/adaptive_certificate_audit.json
python benchmark_adaptive.py --max-scenarios 2000 --output comparison_runs/adaptive_benchmark_2000.json
```

Generated measurements and working reports remain local and are ignored by Git.

## Measure the value of temporal revisits

`no_revisit_plan` and `no_revisit_plan_from_counts` provide an exact comparator
restricted to routes that never return to a spatial cell. They use the same
forecasts, collision-event objective, four cardinal actions, terminal goal,
deadline and deterministic ties as ordinary DP. Waiting is prohibited.

```python
from risk_aware_dp import forecast_counts, no_revisit_plan_from_counts, plan_from_counts

counts = forecast_counts(human_forecasts, shape)
ordinary = plan_from_counts(counts, start, goal, allowed_states, horizon=deadline)
simple = no_revisit_plan_from_counts(counts, start, goal, allowed_states, horizon=deadline)
```

Both count interfaces also accept the compact histograms prepared for the
ordinary planner. If the shortest spatial distance is `D` and the deadline is
`D + S`, any repeated segment is at most `S` moves long. On a cardinal grid,
remembering the last `2 * floor(S / 2)` vertices suffices for exact elementarity.
The comparator is exponential in slack; it does not accelerate ordinary DP or
guarantee better execution success. This specializes established
[short-cycle elimination](https://doi.org/10.1287/ijoc.1040.0117) rather than
introducing a new general elementary-path method. The proof and dominance
argument are documented in [the implementation](src/risk_aware_dp/no_revisit.py).

Run paired synthetic experiments with independent held-out forecasts and
process memory, writing generated results to the ignored output directory:

```sh
python benchmark_revisits.py --output comparison_runs/revisit_benchmark.json
python audit_revisits.py comparison_runs/revisit_benchmark.json
```

## Compare a new algorithm with the paper

From a repository checkout, run the current DP or supply a planner function:

```sh
python compare.py --smoke --output smoke.csv
python compare.py --output results.csv
python compare.py --algorithm my_algorithm.py:plan --output my_algorithm.csv
```

The workflow writes a configuration CSV comparing our DP (or a custom planner) against
recovered A*, MDP, RRT* and **MPRL (repaired)**. The original released MPRL is
available with `--mprl-variant released`; the pinned author files stay unchanged.
Defaults cover all 18 combinations of
10×10, 20×20 and 40×40 maps with K=1,2,4,6,8,10. Generated human layouts are
reproducible and nested across K; their seeds and exact positions are saved in
the CSV. Use `--suite paper` for the original eight published settings, or
`--maps 20 --humans 6` for a 20×20 experiment with six humans.
Missing DQN is explicitly marked unavailable. CSV rows include K, map size,
deadline, quality metrics, measured planning times and an overall score.
Default score weights prioritize quality: safe success 50%, completion 15%,
collision avoidance 25%, completed-route efficiency 9%, and planning efficiency 1%.
Each run also retains `<stem>_overall.csv` with the method ranking and
`<stem>_metric.json` with the weights, runtime budget and metric version.
Auxiliary trial files remain temporary.

Pinned author sources are fetched into the ignored `.comparison_sources/`
cache. Baseline code, maps and results are not included in version control.
An optional `--baseline-cache PATH` avoids repeated baseline training and
labels reused timing data as historical. Defaults run fresh trials in parallel
on up to twelve available CPUs (`--workers auto`). Parallel timing columns are
labeled diagnostic; use `--workers 1` for isolated sequential planning times.
The full 1800 paired trials and all planning budgets are retained.
Use `--planning-budget-seconds 0.1` to set the overall score's runtime reference,
or `--score-weights 0.50,0.15,0.25,0.09,0.01` to specify its five weights.
Previous and new algorithms should use identical benchmark and scoring settings;
see the [overall metric instructions](COMPARISON_WORKFLOW.md#overall-metric).

A generated 50×50 or 100×100 extension enlarges the pinned 40×40 warehouse and the same
manuscript human pairs using endpoint-aligned nearest-neighbor scaling. Its
deadlines are 100/200 moves, versus 98/198-move shortest robot routes. It is explicitly
marked as an additional experiment; the original paper and default grid suites
retain their existing configurations. Run ten humans with isolated timings:

```sh
python compare.py --suite scaled --maps 50 --humans 10 --workers 1 \
    --score-weights 0.50,0.15,0.25,0.09,0.01 --output scaled50.csv
```

Use `--maps 100 --output scaled100.csv` for the 100×100 experiment.

The metric JSON retains configuration details and the verified base-map source
plus scaling recipe; the CSV retains the actual human start/goal coordinates.
The repaired variant fixes anchor-action reuse, legal-action handling, move
deadlines, candidate bookkeeping and empty candidate sets. It retains MPRL's
Q-learning, geometric filtering and risk objective; no DP or A* route is used
to rescue it. An ordinary lack of a complete candidate remains a no-path trial.
Forecast and execution random streams are independent of planner decisions, and
all methods receive the same held-out future. Variant and protocol identities
are recorded in the CSV and metric JSON. See the
[repair and comparison details](COMPARISON_WORKFLOW.md#mprl-implementation-repair).

The original released MPRL can enter an obstacle or an unvisited state absent
from its Q-table on this extension. With `--mprl-variant released`,
`--baseline-failures record` counts that
documented exception as an unsuccessful no-path trial, retaining its reason
and time until failure. The common forecasts still run for the other methods.
This released mode does not repair Q-values or routes; unrelated exceptions abort.
The default failure policy remains `abort`.

On the local machine with 12 logical CPUs, a 180-trial comparison improved from 123.53 seconds
to 10.86–10.93 seconds (11.30–11.38×), with exact matching paths, forecasts,
execution tapes and scores. See [the workflow guide](COMPARISON_WORKFLOW.md)
and `benchmark_comparison.py` for the benchmark scope and reproduction command.

MDP training is accelerated with a source-equivalent C++ kernel, retaining all
4000 episodes per trial and matching the original Q values, routes and random
streams. `--mdp-backend python` selects the original Python learner. The CSV
records the selected backend; compilation is cached outside planning timers.

Visualize a comparison CSV with Matplotlib:

```sh
python -m pip install matplotlib
python visualize.py results.csv
python visualize.py results.csv --output performance.svg
python visualize.py results.csv --view heatmap --metric success
python visualize.py results.csv --view comparison --metric success
python visualize.py results.csv --view gap --metric success
python visualize.py results.csv --view curves
```

The default writes only `results_dashboard.png`: success, DP success gaps,
collision events and planning time in one figure, with metrics in rows,
map sizes in columns and one shared legend. Planning time uses a logarithmic
scale. Missing methods remain unavailable.
Use `--scoring source` for the original evaluator or `--time-scale linear`.
The heatmap view places map sizes and K on the same panel for each method;
layout seeds are separated and missing cells remain gray. Select `events`,
`completion` or `time` with `--metric` to inspect the other measures.
The comparison view puts all methods on shared axes, with map sizes side by
side and DP highlighted. The gap view shows DP's advantage over each baseline:
success/completion differences are in percentage points, events are saved
events per trial, and time differences are saved seconds. Positive favors DP;
negative favors the baseline. Matching trial counts and execution seed ranges
are required for gaps. Separate files such as `results_comparison_success.png`
and `results_gap_success.png` preserve the overview and heatmap outputs. Layouts
and deadlines remain separate; gaps are descriptive, without significance tests.
Use `--view curves` for the earlier overview including goal completion. The
combined default can also be selected explicitly with `--view dashboard`.

See [the workflow guide](COMPARISON_WORKFLOW.md) and
[planner interface example](comparison_workflow/example_algorithm.py).

```sh
python -m unittest discover -s comparison_workflow/tests -v
```
