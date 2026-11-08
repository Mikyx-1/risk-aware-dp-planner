"""Standalone planner taking map and human start/goal coordinates."""

import random
import time

from .forecasting import HumanForecaster, _coordinate, _integer
from .planning import plan_from_counts


def plan(*, shape, obstacles, start, goal, human_starts, human_goals,
         scenarios=2000, horizon=80, seed=None, allow_wait=False, factor=0.1,
         backend="compact"):
    """Return a route minimizing forecast expected vertex/head-on events.

    ``shape`` is (height, width); all coordinates are (x, y). Four cardinal
    robot actions are used, with waiting enabled only by ``allow_wait=True``.
    Goal arrival ends the task. Equal-risk routes prefer earlier arrival.
    ``seed`` controls a private random generator, leaving global RNG untouched.

    The return dictionary includes ``path``, ``steps``, and
    ``forecast_expected_conflicts``. The default compact backend streams
    forecasts into deadline-feasible event counts without saving trajectories.
    ``backend="dense"`` selects the original implementation for comparison.
    In compact mode ``forecasting_seconds`` includes histogram accumulation;
    ``histogram_seconds`` is zero because these operations are fused.
    """
    began = time.perf_counter()
    if backend not in ("compact", "dense"):
        raise ValueError('backend must be "compact" or "dense"')
    scenarios = _integer(scenarios, "scenarios", minimum=1)
    horizon = _integer(horizon, "horizon", minimum=0)
    model = HumanForecaster(shape, obstacles, human_starts, human_goals, factor)
    start = _coordinate(start, model.width, model.height, "start")
    goal = _coordinate(goal, model.width, model.height, "goal")
    if not model.legal[start[1] * model.width + start[0]]:
        raise ValueError("Robot start must be traversable")
    if not model.legal[goal[1] * model.width + goal[0]]:
        raise ValueError("Robot goal must be traversable")
    if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) > horizon:
        raise ValueError("Goal cannot be reached within the prediction horizon")
    allowed = {(cell % model.width, cell // model.width)
               for cell in range(model.grid_size) if model.legal[cell]}
    if backend == "compact":
        from .compact import prepare_layout, plan_from_compact_counts

        before = time.perf_counter()
        layout = prepare_layout((model.height, model.width), start, goal,
                                allowed, horizon=horizon, allow_wait=allow_wait)
        layout_seconds = time.perf_counter() - before
        before = time.perf_counter()
        counts = model.simulate_counts(scenarios, horizon, layout=layout,
                                       rng=random.Random(seed))
        forecasting_seconds = time.perf_counter() - before
        result = plan_from_compact_counts(counts)
        result["layout_seconds"] = layout_seconds
        result["forecast_counting_seconds"] = forecasting_seconds
        result["histogram_seconds"] = 0.0
        result["histogram_timing"] = "included_in_forecasting_seconds"
    else:
        before = time.perf_counter()
        forecasts = model.simulate(scenarios, horizon, rng=random.Random(seed))
        forecasting_seconds = time.perf_counter() - before
        counts = forecasts.event_counts()
        result = plan_from_counts(counts, start, goal, allowed, allow_wait, horizon)
    result["forecasting_seconds"] = forecasting_seconds
    result["forecast_scenarios"] = scenarios
    result["backend"] = backend
    result["total_seconds"] = time.perf_counter() - began
    return result
