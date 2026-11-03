"""Standalone public API validation and end-to-end objective checks."""
import random
import shutil
import unittest

import numpy as np

from risk_aware_dp import plan
from risk_aware_dp.forecasting import HumanForecaster
from risk_aware_dp.planning import direct_events, time_expanded_plan


class InputValidationTests(unittest.TestCase):
    def task(self, **updates):
        arguments = dict(shape=(3, 3), obstacles=set(), start=(0, 0), goal=(2, 2),
                         human_starts=[(0, 2)], human_goals=[(2, 0)],
                         scenarios=4, horizon=6, seed=9)
        arguments.update(updates)
        return arguments

    def test_obstacle_coordinates_cannot_wrap_or_truncate(self):
        for obstacles in ({(-1, 0)}, {(3, 0)}, {(0, 3)}, {(1.25, 1)}):
            with self.subTest(obstacles=obstacles), self.assertRaises(ValueError):
                plan(**self.task(obstacles=obstacles))

    def test_robot_and_human_coordinates_must_be_valid_and_traversable(self):
        invalid = [dict(start=(-1, 0)), dict(goal=(3, 2)),
                   dict(start=(0.25, 0)), dict(goal=(2, 1.5)),
                   dict(human_starts=[(3, 0)]), dict(human_goals=[(-1, 0)]),
                   dict(human_starts=[(0.5, 2)]), dict(human_goals=[(1, 0.25)]),
                   dict(obstacles={(0, 0)}), dict(obstacles={(2, 2)}),
                   dict(obstacles={(0, 2)}), dict(obstacles={(2, 0)})]
        for update in invalid:
            with self.subTest(update=update), self.assertRaises(ValueError):
                plan(**self.task(**update))

    def test_counts_horizon_and_shape_require_integer_ranges(self):
        invalid = [dict(scenarios=0), dict(scenarios=-1), dict(scenarios=2.5),
                   dict(horizon=-1), dict(horizon=5.5),
                   dict(shape=(0, 3)), dict(shape=(-1, 3)), dict(shape=(3.5, 3))]
        for update in invalid:
            with self.subTest(update=update), self.assertRaises(ValueError):
                plan(**self.task(**update))

    def test_mismatched_human_arrays_and_invalid_motion_factor(self):
        for update in (dict(human_goals=[]), dict(human_starts=[]),
                       dict(factor=-0.01), dict(factor=0.26), dict(factor=float("nan"))):
            with self.subTest(update=update), self.assertRaises(ValueError):
                plan(**self.task(**update))


@unittest.skipUnless(shutil.which("g++"), "Forecasting requires a C++17 g++ compiler")
class EndToEndTests(unittest.TestCase):
    def test_public_plan_matches_forecasts_and_direct_event_cost(self):
        shape = (5, 7)
        obstacles = {(1, 1), (2, 1), (4, 3), (5, 3)}
        start, goal = (0, 0), (6, 4)
        starts, goals = [(0, 2), (6, 2)], [(6, 2), (0, 2)]
        scenarios, horizon, seed = 17, 12, 19
        result = plan(shape=shape, obstacles=obstacles, start=start, goal=goal,
                      human_starts=starts, human_goals=goals, scenarios=scenarios,
                      horizon=horizon, seed=seed)
        model = HumanForecaster(shape, obstacles, starts, goals)
        forecasts = model.simulate(scenarios, horizon,
                                   rng=random.Random(seed)).coordinates().transpose(0, 2, 1, 3)
        allowed = {(x, y) for y in range(shape[0]) for x in range(shape[1])} - obstacles
        expected = time_expanded_plan(forecasts, start, goal, shape, allowed, False, horizon)
        for key in ("path", "steps", "forecast_total_conflicts", "forecast_expected_conflicts"):
            self.assertEqual(result[key], expected[key])
        self.assertEqual(int(direct_events(result["path"], forecasts).sum()),
                         result["forecast_total_conflicts"])
        self.assertTrue(all(point in allowed for point in result["path"]))
        self.assertEqual(result["path"][0], start)
        self.assertEqual(result["path"][-1], goal)
        self.assertLessEqual(result["steps"], horizon)

    def test_public_seed_repeats_and_does_not_consume_global_randomness(self):
        arguments = dict(shape=(3, 3), obstacles=set(), start=(0, 0), goal=(2, 2),
                         human_starts=[(0, 2)], human_goals=[(2, 0)],
                         scenarios=7, horizon=6, seed=21)
        before = random.getstate()
        first, second = plan(**arguments), plan(**arguments)
        self.assertEqual(before, random.getstate())
        for key in ("path", "steps", "forecast_total_conflicts", "forecast_expected_conflicts"):
            self.assertEqual(first[key], second[key])


if __name__ == "__main__":
    unittest.main()
