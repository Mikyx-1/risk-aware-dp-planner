# Compare a new algorithm with every Table 5 method

Run commands from a repository checkout. The entry point is `compare.py`. It compares
your fixed-path planner with the authors’ recovered **A*, MDP, RRT and MPRL**
implementations. No baseline is silently omitted or replaced with our planner.

```sh
# Optional explicit setup; regular comparison commands fetch missing sources.
python compare.py --fetch-baselines

# Verify all pinned baseline sources; no planning or training.
python compare.py --check

# Fast synthetic end-to-end wiring check, explicitly not performance evidence.
python compare.py --smoke

# Current shipped DP against every baseline, at K=2,4,6,8,10.
python compare.py --output comparison_runs/current_dp

# A new implementation: change the function, not the comparison harness.
python compare.py --algorithm my_algorithm.py:plan --output comparison_runs/new_algorithm
```

Existing output directories are refused. Omitting `--output` creates a new
timestamped directory under `comparison_runs/`. Every completed run writes
`report.md`, `results.csv`, `summary.json`, `manifest.json`, `trials.jsonl` and
the shared execution tapes.

## New algorithm interface

Copy `comparison_workflow/example_algorithm.py` to `my_algorithm.py` and replace
the planner body:

```python
def plan(problem, forecasts, rng):
    # problem: immutable public map, start/goal, human starts/goals and budget.
    # forecasts: read-only copy, shape (scenarios, humans, horizon+1, 2).
    # Coordinates are (x,y); the time-zero frame is included.
    # Use rng for reproducible private randomness.
    route = your_planner(problem, forecasts, rng)
    return route  # Or {'path': route}; None/[] means no path.
```

Module entry points (`my_package.planner:plan`) also work. Routes must begin
at `problem.start`, use legal cardinal moves, and stop upon reaching the goal.
Waiting is disabled. No-path, partial routes and over-budget routes remain in
the trial denominator; over-budget routes execute only their valid deadline
prefix. Invalid geometry or an unexpected implementation exception makes the
study incomplete instead of skipping a seed or manufacturing a successful run.

`problem` exposes `shape` (height, width), `obstacles`, `allowed_states`, `start`,
`goal`, `human_starts`, `human_goals`, `horizon`, `scenarios`, `episodes` and
`human_factor`. The held-out execution future and its RNG state are never
planner inputs. Python and legacy NumPy RNGs are privately seeded and restored,
including around imports. Seed other libraries from `rng` when needed.

An algorithm that performs its own forecasting can set
`plan.uses_forecasts = False`. It receives `None` instead of shared forecasts
and is charged only the work performed in `plan`; public human-model parameters
remain in `problem`. If your planner loads model assets, optionally list them
in `plan.comparison_files` (prefer absolute paths) to hash and freeze those
assets with the planner source.

## Standard experiment and development runs

Defaults match the Table 5 task: historical 40×40 warehouse, first K humans in
manuscript order, K=2,4,6,8,10, 80 robot moves, fixed routes, 100 paired trials
per K, 2000 forecasts, 4000 Q episodes and up to 2000 MPRL candidates. One
common source-law human execution is generated only after every route is fixed.
The source simulator’s forecast-state carryover is retained.

```sh
# Fewer trials while retaining the paper's algorithm parameters.
python compare.py --algorithm my_algorithm.py:plan --rounds 5

# Parallel quality evaluation; timing is then explicitly diagnostic.
python compare.py --algorithm my_algorithm.py:plan --workers 4 --rounds 100

# Select a subset, or use fresh seeds for final confirmation.
python compare.py --algorithm my_algorithm.py:plan --humans 4,8,10 --seed 20270101
```

The original MDP learner is computationally expensive. A complete first run
can take hours. The default baseline cache avoids repeating that work for
each new algorithm. Cache entries include problem/settings/seeds and pinned
baseline implementation identities, but exclude candidate code. Changing a
baseline or relevant setting invalidates its cache. Cached forecasts and plans
are separate from execution tapes; the new candidate is chosen before a
cached execution tape is opened. Cache corruption fails closed.

```sh
# Default cache is comparison_cache/; choose another location if useful.
python compare.py --algorithm my_algorithm.py:plan --baseline-cache /tmp/paper_baselines

# Recompute baselines when collecting fresh planning-time comparisons.
python compare.py --algorithm my_algorithm.py:plan --no-cache --workers 1 --rounds 3
```

Cached baseline times and shared forecast allocations are historical references,
not fresh speed measurements. Candidate selection time is measured anew.
Without caching and with one worker, the observed planning costs are sequential
but implementation-specific: MPRL uses validated source-equivalent native
adapters while MDP retains the authors’ Python learner. Shared forecasting plus
candidate selection is a component allocation, not a direct standalone timer.
Preparation, imports, compilation and evaluation are excluded and recorded
separately. No runtime number is presented as a reproduction of Table 5 hardware.

## Reports and reproducibility

Reports include stable-human-ID physical collision counts, collision-free goal
success, goal completion, no-path/deadline failures, source-evaluator scores,
planning times and paired gains against every baseline. Contacts are reported
both across all trials and conditional on goal completion, so a planner that
never moves cannot look like a successful safe planner. Parallel timings and
synthetic smoke reports are explicitly labeled. All planned seeds and methods
must be present before a run is complete.

Author source files are downloaded from immutable GitHub revisions into the
ignored `.comparison_sources/` directory. Snapshots are verified by pinned
hashes before use. `--baseline-source-dir PATH` selects another source cache;
`--offline` requires an existing cache and disables automatic downloads.
A*/MDP come from `c5e974d4`; the historical RRT driver calls
`rrt_star` from `3bd5a073` (5000 iterations, goal sampling 0.1, radius 3.0).
Archived A* and RRT lack the human-risk term described in the manuscript, so
these are authenticated recovered implementations, not verified generators of
the final published tables. DQN is outside the requested Table 5 suite.

Requirements are Python 3.10+, NumPy, a C++17 compiler, and network access for
the first source download. The native adapters and independent tape scorer
are included as workflow support code. No research-workspace directory,
paper PDF, author source copies, map file or experiment output is required in
Git. Source downloads and generated caches/results are ignored. Inspect the
pinned source inventory with `--check`.

```sh
python -m unittest discover -s comparison_workflow/tests -v
```
