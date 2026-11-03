"""Standalone planner taking map and human start/goal coordinates."""

import random
import time

from .forecasting import HumanForecaster, _coordinate, _integer
from .planning import time_expanded_plan


def plan(*, shape, obstacles, start, goal, human_starts, human_goals,
         scenarios=2000, horizon=80, seed=None, allow_wait=False, factor=0.1):
    """Return a route minimizing forecast expected vertex/head-on events.

    ``shape`` is (height, width); all coordinates are (x, y). Four cardinal
    robot actions are used, with waiting enabled only by ``allow_wait=True``.
    Goal arrival ends the task. Equal-risk routes prefer earlier arrival.
    ``seed`` controls a private random generator, leaving global RNG untouched.

    The return dictionary includes ``path``, ``steps``, and
    ``forecast_expected_conflicts``. Generated forecasts include time zero.
    """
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
    before = time.perf_counter()
    forecasts = model.simulate(scenarios, horizon, rng=random.Random(seed))
    coordinates = forecasts.coordinates().transpose(0, 2, 1, 3)
    forecasting_seconds = time.perf_counter() - before
    allowed = {(cell % model.width, cell // model.width)
               for cell in range(model.grid_size) if model.legal[cell]}
    result = time_expanded_plan(coordinates, start, goal,
                               (model.height, model.width), allowed,
                               allow_wait, horizon)
    result["forecasting_seconds"] = forecasting_seconds
    result["forecast_scenarios"] = scenarios
    return result
