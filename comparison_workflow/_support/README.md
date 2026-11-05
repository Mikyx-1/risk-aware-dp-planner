These are first-party adapters used by the comparison workflow. They contain
native acceleration, forecast conversion, and common-future scoring code; the
authors' Python implementations and warehouse map are fetched separately into
the ignored source cache using the commit and SHA-256 pins in `../sources.py`.

`accelerated_source.py` installs the native Q-learning and human-simulation
adapters into freshly loaded author definitions. The literal kernels preserve
the released implementation's random-number consumption, human ordering,
forecast carryover, and simulator side effects. `forecast_fast.py` supplies the
forecast data representation and geometric helpers. `execution_tapes.py`
records one human future after every planner has selected its route, then
scores each route against that same future.

The Python wrappers build their C++ kernels in the operating system's temporary
directory. Generated binaries, source caches, and comparison outputs do not
belong in the repository. The comparison adapter checks original-source
collision scoring against tape replay on every uncached trial. Its synthetic
smoke run verifies wiring and is not performance evidence for the paper.
