# Compare a planner with the paper's methods

From a repository checkout:

```sh
python compare.py --output results.csv
```

The command retains the requested configuration CSV, a companion
`<stem>_overall.csv` ranking, and `<stem>_metric.json` scoring settings.
Each configuration row describes one planner on one map/human configuration.
Our DP is compared with recovered author A*, MDP,
RRT* and **MPRL (repaired)** by default. Select `--mprl-variant released` to
reproduce the original implementation behavior. DQN rows are explicitly marked unavailable because its
author implementation has not been identified; their measurements remain blank.

The default `--suite grid` runs **18 map × human-count combinations**:
10×10, 20×20 and 40×40, each with K=1,2,4,6,8,10. Every combination uses
100 paired trials, for 1800 total. Deadlines are 20/40/80 moves by map size.
`--workers auto` is the default: up to twelve available CPUs execute independent
trials, bounded by CPU affinity and the number of scheduled trials. Use
`--workers 1` for isolated sequential planning timings, or an explicit positive
worker count to tune throughput and memory use. Progress includes elapsed time,
worker count and completed trials per second. Smoke mode stays sequential.

These additional experiments use fixed generated human layouts. The default
layout seed is 20261107; starts/goals are distinct connected traversable cells
excluding robot endpoints, with the same first K pairs as K increases. CSV
fields identify the extra suite, layout seed and exact human positions. To
test generality across layouts, supply several `--layout-seeds` values.

Use `--suite paper` for the original eight published configurations:

| Grid | Human counts K | Move deadline |
|---|---|---|
| 10×10 | 1 | 20 |
| 20×20 | 1 | 40 |
| 40×40, single crossing human | 1 | 80 |
| 40×40, manuscript human order | 2, 4, 6, 8, 10 | 80 |

The CSV includes configuration ID, K, map rows/columns, deadline, method, trial
counts, collision events, collision-free goal success, goal completion, reward,
path length and measured planning times in seconds. Success columns ending in
`_pct` use percentages. Physical scores retain stable human identities; source
scores preserve the original paper-code evaluator and appear alongside them.

Timing columns identify sequential/parallel measurement, fresh/cached costs,
and their scope. DP's planning cost allocates shared forecasting plus route
selection; it is not a direct standalone timer. Baselines use their recorded
planning timers. Compilation, imports, environment setup and execution scoring
are excluded. Parallel timings are diagnostic. No time is claimed to reproduce
the paper's hardware measurements.

Existing output files are never overwritten. Omitting `--output` creates a
`comparison_runs/results_<timestamp>.csv` file. Working trials, tapes, JSON and
Markdown are temporary and removed after the command; the metric settings
JSON is retained alongside the two CSVs. Explicit source and
baseline caches may persist separately.

## MPRL implementation repair

The default `--mprl-variant repaired` is a separately identified implementation
of the recovered MPRL method. The verified author source cache is never edited.
`--mprl-variant released` retains the source-equivalent adapters and original
random-stream protocol for reproducing historical runs.

The repair applies a branch action only at its selected anchor, validates legal
transitions, initializes missing legal Q entries to the learner's zero default,
keeps action sequences aligned with accepted moves, and measures deadlines in
moves. Only complete routes within the deadline enter the returned candidate
set. Candidate queues track explored branches and respect the configured cap.
An empty candidate set becomes an ordinary unsuccessful no-path trial instead
of an exception or an incomplete route presented as a candidate.

Training keeps the released learner's actual until-goal episode semantics and
the configured episode count. Its nominal 100-step counter never advanced in
the author implementation; imposing that cap would prevent a 198-move route
from reaching the goal during training. The repair checks reachability before
training so disconnected tasks cannot trap that loop. It does not add learned
values, increase training budgets or use a different planner to supply a route.
The MPRL geometric filter retains its selection rule, with repairs for the
unprocessed final candidate and rectangular-grid border coordinates. Its
risk-selection objective is retained.

In repaired runs, forecast and execution RNGs use separate derived seeds,
independent of training and candidate-generation draws. All methods see the
same forecasts and execution tape, generated only after their routes are fixed.
Simulator carryover behavior is retained. These worlds differ from historical
released-mode runs with the same numeric seed; use a fresh repaired run to
compare methods. Variant, protocol, repair hashes and diagnostics are recorded.
MPRL timing also includes construction of its legal-action cache and human
simulator, matching the scope of MDP construction. Shared forecasting charges
DP for human-simulator setup as well.

These repairs support a controlled comparison with the declared implementations.
They do not turn recovered A*/RRT* into the manuscript's risk-aware versions or
supply the missing author DQN. A ranking must identify those limitations and
must not use the old crashing MPRL runs as evidence of algorithmic superiority.

## Overall metric

`comparison_workflow/overall.py` computes a versioned weighted geometric score
from the raw physical trial outcomes. The default weights prioritize quality.
For each method and configuration, the utilities and weights are:

| Criterion | Utility from 0 to 1 | Default weight |
|---|---|---|
| Safe success | Fraction of all trials reaching the goal without collisions | 50% |
| Completion | Fraction of all trials reaching the goal | 15% |
| Collision avoidance | `1 / (1 + mean physical collision events)` | 25% |
| Path efficiency | Static shortest-path steps / mean steps of goal-completed routes | 9% |
| Planning efficiency | `1 / (1 + mean planning seconds / budget seconds)` | 1% |

The configuration score is `100 * product(utility ** weight)`. The method's
overall score is the equally weighted mean of its configuration scores.
Shortest paths use four cardinal moves and the actual obstacles. Unsuccessful
routes remain in the success/completion denominators and are excluded only
from the completed-route length mean. No completed routes gives zero path
efficiency and a zero score. Unavailable methods and incomplete studies have
blank scores. Every configuration CSV retains the component utilities,
completed-route length, metric version, weights, runtime budget, and score status.

The default runtime budget is 0.1 seconds, a normalization reference rather than
a planner timeout. To change it or the weights, use:

```sh
python compare.py --workers 1 --planning-budget-seconds 0.1 \
    --score-weights 0.50,0.15,0.25,0.09,0.01 --output previous.csv
python compare.py --workers 1 --planning-budget-seconds 0.1 \
    --score-weights 0.50,0.15,0.25,0.09,0.01 \
    --algorithm my_algorithm.py:plan --output new.csv
```

Weights follow the table order and must be positive, finite and sum to one.
Compare `previous_overall.csv` and `new_overall.csv` using the same
configurations, seed ranges, planning settings, weights and runtime budget.
The companion metric JSON records the profile; the engine manifest also freezes
it with the algorithm source hashes. A changed formula requires a new metric
version. Scores depend on the chosen trade-offs, and safe success overlaps
completion and collision avoidance, so retain the raw metrics alongside rankings.

Use fresh `--workers 1` runs for timing-based comparisons. Parallel, cached and
synthetic smoke scores remain explicitly labeled; their rankings describe those
measurements. This integration calculates all components from the same run;
the earlier analysis combined a full quality run with a separate timing pilot.

## Select settings

```sh
# Inspect settings without running planners.
python compare.py --list-configs

# Only 20×20 with six humans.
python compare.py --maps 20 --humans 6 --output map20_k6.csv

# Original published configuration selection.
python compare.py --suite paper --output paper.csv

# Independent human-layout seeds, while keeping K nested within each layout.
python compare.py --layout-seeds 20261107,20261108,20261109 --output layouts.csv

# Verify cached sources without training.
python compare.py --check

# Fast synthetic wiring check; this is not paper performance evidence.
python compare.py --smoke --output smoke.csv

# Retain paper algorithm settings, with fewer trials for development.
python compare.py --rounds 5 --output pilot.csv

# Table 5 only, or a selected human-count subset.
python compare.py --suite table5 --output table5.csv
python compare.py --suite table5 --humans 4,8,10 --output selected.csv

# Parallel quality runs label timing as diagnostic.
python compare.py --workers 4 --output parallel_quality.csv

# Isolated sequential implementation timings.
python compare.py --workers 1 --output sequential_timing.csv
```

Defaults retain 2000 human forecasts, 4000 Q-learning episodes, a 2000-candidate
limit and the scenario-specific deadlines. Paths use four cardinal moves,
without waiting or online replanning. All routes are fixed before one common
held-out human execution. Source forecast-state carryover is retained.

MDP uses source-equivalent native C++ training by default. Every trial still
performs all 4000 training episodes with the original Q updates, tie handling,
Python/NumPy random streams and human simulator state. The CSV's `mdp_backend`
column identifies the backend. Compilation is cached locally and excluded
from per-method planning timers. To execute the unchanged, slower Python
learner for reference checks, pass `--mdp-backend python`.

An earlier sequential MDP benchmark, one full-setting input per paper configuration,
measured 451.46 seconds for the original comparison and 15.60 seconds for the
native comparison (28.95× overall; every configuration exceeded 10×). All five
routes/scores, forecasts and execution tapes matched exactly, as did all MDP Q
values, 4000 episode rewards, RNG states and human simulator state. These
eight-input timings used an already compiled library and one pinned CPU with
ambient system load; they are not a measured old-versus-new run of all 800
trials or a hardware-independent ratio. A separate actual CLI invocation
including fresh native compilation, process startup, CSV export and cleanup
took 16.66 seconds, or 27.09× faster than the original trial total.

To run a fresh paired timing check locally (the original backend is slow):

```sh
time python compare.py --suite paper --rounds 1 --workers 1 --mdp-backend python --output original_timing.csv
time python compare.py --suite paper --rounds 1 --workers 1 --mdp-backend native --output native_timing.csv
```

Both commands retain the full training/forecast settings and use the same
seeds. The default comparison still runs 100 trials per configuration.

Implementation optimizations avoid copying immutable candidate paths, cache
fixed Q-table decisions and transitions, encode SIM candidates once, and generate
the exact Python MT19937 forecast stream
inside the native kernel instead of building and replaying unused draws.
MDP avoids discarded intermediate path buffers, while source loading reuses
compiled code with fresh namespaces. Execution clones copy mutable state and
reuse read-only geometry. All seeded algorithms and scoring rules are retained.

To compare an original checkout with this implementation using full planning
budgets and exact per-trial output checks:

```sh
python benchmark_comparison.py --before-root /path/to/original/checkout \
    --rounds 10 --workers auto --output comparison_speedup.json
```

This runs 180 paired trials per variant across all 18 grid configurations:
original sequential, optimized sequential, then optimized parallel. It compares
all paths, forecast hashes, execution-tape arrays, statuses and scores exactly.
The elapsed study time includes preparation, pool startup and reports; Python
startup and equivalence checks are outside the timer. Native compilation is
cached locally; cold first-run compilation adds setup time. No result cache is
used. Short runs and machines with fewer CPU cores have smaller speedups.

On an Intel i5-12400F (6 physical cores, 12 logical CPUs), the original native
comparison took **123.53 seconds** for those 180 full-budget trials with one
worker. The optimized automatic 12-worker runs took **10.86 and 10.93 seconds**,
or **11.30–11.38× faster**, including worker startup and report generation.
With one worker, the optimized run took **64.92 seconds** (**1.90× faster**);
the 11× throughput gain combines implementation changes with parallel trials.
Every checked path, forecast, execution-tape array, status and score matched
exactly. These measurements used warm compiled kernels, fresh results and no
baseline result cache. See `comparison_speedup.json` for the recorded settings,
source identities and measurements; this is a throughput comparison, and the
parallel per-method planning times remain diagnostic.

The full default CLI also completed all **1800 paired trials**, exporting 90
available-method rows and 18 explicitly unavailable DQN rows. Its recorded
trial-loop time was **99.31 seconds**, including worker startup and trial
preparation but excluding final report/CSV generation and cleanup. All 100
rounds per configuration, original budgets, seed ranges and fresh timing
labels were verified in the resulting CSV.

The optional `--baseline-cache PATH` reuses verified baseline quality data. CSV
rows then label the reused timings as historical. Default runs measure fresh
planning costs. `--no-cache` disables a supplied cache.

```sh
python compare.py --baseline-cache /tmp/paper_baselines --output cached.csv
```

## Custom planner

Copy `comparison_workflow/example_algorithm.py` and implement:

```python
def plan(problem, forecasts, rng):
    # Immutable public problem; read-only forecasts include time zero.
    # No held-out execution future is supplied.
    return route  # Integer (x,y) coordinates, starting at problem.start.
```

```sh
python compare.py --algorithm my_algorithm.py:plan --output my_algorithm.csv
```

Package entry points (`my_package.planner:plan`) also work. A result may be a
route or `{'path': route}`; `None`/empty routes record a planning failure.
No-path, incomplete and over-budget trials remain in the success denominator.
Invalid geometry or unexpected implementation exceptions make the study
incomplete. Failed partial studies may retain a CSV clearly marked incomplete.
No failed seed is silently repaired, replaced or omitted.

Python and legacy NumPy RNG state is isolated per planner. Seed other libraries
from `rng` as needed. A planner performing its own forecasting can set
`plan.uses_forecasts = False`; it receives `None` and is charged its own work.
Optional model assets can be declared in `plan.comparison_files` for hashing.

## Visualize method comparisons

The default merges all comparisons into one image with metrics in rows, map sizes in
columns and a shared legend:

```sh
python visualize.py grid_results.csv
```

This writes only `grid_results_dashboard.png`, covering success, DP success gaps,
collision events and planning time. Each metric uses a consistent vertical
scale across maps. PNG, SVG and PDF output are supported with `--output`.

With Matplotlib installed, compare methods on shared axes with one panel per
map, or inspect signed DP advantages over each baseline:

```sh
python visualize.py grid_results.csv --view comparison --metric success
python visualize.py grid_results.csv --view gap --metric success
python visualize.py grid_results.csv --view comparison --metric events
python visualize.py grid_results.csv --view comparison --metric time
```

Outputs use distinct names such as `grid_results_comparison_success.png` and
`grid_results_gap_success.png`. Success/completion gaps are DP minus baseline
in percentage points. Event/time gaps are baseline minus DP, so positive always
favors DP. Gaps require matching trial counts and execution seed ranges; missing
measurements stay missing. Layout seeds and deadlines are kept separate. These
are descriptive differences without statistical significance estimates. The
earlier overview (`--view curves`) and `--view heatmap` are also available.

## Sources and fidelity

Pinned public author sources and map inputs are fetched automatically into the
ignored `.comparison_sources/` cache. `--fetch-baselines` performs setup alone;
`--baseline-source-dir PATH` selects an external cache; `--offline` disables
network setup. Source bytes are hash-verified before execution.

A*/MDP come from historical commit `c5e974d4`; RRT* comes from `3bd5a073`, with
5000 iterations, goal sampling 0.1 and radius 3.0. Recovered A* and RRT* lack the
human-risk costs described in the manuscript. These are authenticated author
snapshots, not verified generators of the final published tables. Released MPRL
uses validated source-equivalent native adapters; the default repaired variant
is labeled separately. MDP training is source-equivalent. Missing DQN prevents a claim of
complete reproduction of Table 4. Results remain controlled reruns under the
declared seeds rather than exact numerical reproduction of unpublished streams.

Requirements: Python 3.10+, NumPy, a C++17 compiler, and network access for the
first source download. No research-workspace directory, paper PDF, author code,
map copies or experiment outputs are required in version control.

```sh
python -m unittest discover -s comparison_workflow/tests -v
```
