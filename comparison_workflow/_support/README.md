These are first-party adapters used by the comparison workflow. They contain
native acceleration, forecast conversion, and common-future scoring code; the
authors' Python implementations and warehouse map are fetched separately into
the ignored source cache using the commit and SHA-256 pins in `../sources.py`.

`accelerated_source.py` installs the native Q-learning and human-simulation
adapters into freshly loaded author definitions. The literal kernels preserve
the released implementation's random-number consumption, human ordering,
forecast carryover, and simulator side effects. Human forecasting transfers
Python's MT19937 state to native code and returns the exact consumed state,
including continuation after mixed `random()`/`getrandbits()` calls; the cached
Gaussian value is retained. The kernel resets occupancy only at touched cells,
so each simulated step scales with the human count rather than the grid area.

Candidate generation retains the source method and replaces its outer work
queue snapshots with dictionary copies. Paths/actions are immutable tuples and
the source never mutates the metadata records, so recursively copying those
records is unnecessary. Only that method receives the replacement; simulator
and other source deep copies retain their original behavior.
`candidate_cache.py` retains the source generation loop and greedy control
flow while caching decisions from each trial's fixed Q table and static
transitions. Anchor scans use the known unique path positions, retain source
action ordering and strict thresholds, and make the same random calls.
`sim_fast.py`
encodes candidates once per SIM filter call and reuses their positions,
displacements, and norms for later comparisons. Candidate order, border tests,
left-to-right floating-point accumulation, filtering, and RNG state match the
source. `forecast_fast.py` supplies the forecast data representation and
geometric helpers. `execution_tapes.py`
records one human future after every planner has selected its route, then
scores each route against that same future.

The Python wrappers build their C++ kernels in the operating system's temporary
directory. Generated binaries, source caches, and comparison outputs do not
belong in the repository. The comparison adapter checks original-source
collision scoring against tape replay on every uncached trial. Its synthetic
smoke run verifies wiring and is not performance evidence for the paper.

`tests/test_mprl_acceleration.py` checks ordered candidate outputs and final
RNG state, source SIM selections and distance values, original forecast paths
and mutated simulator fields, and MT19937 continuation across twist and odd-word
boundaries. These checks use small source-backed tasks, without substituting
reduced workloads for timing benchmarks.
