"""Audits for paired sampling, event evaluation and uncensored timing reports."""
import sys
import types
import unittest
from unittest import mock

import numpy as np

from benchmark_adaptive import encoded_events, evaluate_case, make_case, summarize
from risk_aware_dp import direct_events


class AdaptiveBenchmarkTests(unittest.TestCase):
    def test_encoded_events_match_direct_identity_preserving_scoring(self):
        rng = np.random.default_rng(20261108)
        for humans in (0, 1, 5):
            forecasts = rng.integers(0, (4, 3), size=(23, humans, 6, 2))
            cells = (forecasts[..., 1] * 4 + forecasts[..., 0]).transpose(0, 2, 1)
            for path in ([(0, 0)], [(0, 0), (1, 0), (1, 1)],
                         [(0, 0), (1, 0), (0, 0), (0, 1), (1, 1)]):
                np.testing.assert_array_equal(encoded_events(path, cells, 4),
                                              direct_events(path, forecasts))

    def test_scene_selected_reproducibly_before_forecast_seed_and_budget(self):
        for family in ("rooms", "slalom", "blocks"):
            small = make_case(family, 8, .06, 2, 1, 64, 16)
            large = make_case(family, 8, .06, 2, 1, 256, 128)
            for key in ("shape", "obstacles", "start", "goal", "human_starts",
                        "human_goals", "horizon", "forecast_seed", "execution_seed"):
                self.assertEqual(small[key], large[key])
            self.assertNotEqual(small["forecast_seed"], small["execution_seed"])

    def test_summary_retains_uncertified_cases_and_negative_time_savings(self):
        rows = [dict(epsilon=.25, adaptive=dict(certified=True, wall_seconds_median=.1),
                     fixed=dict(wall_seconds_median=.2), forecast_fraction=.25,
                     time_ratio=.5, saved_wall_seconds=.1,
                     heldout_event_difference=-.1, heldout_success_difference=.02,
                     full_budget_empirical_difference=.1),
                dict(epsilon=.5, adaptive=dict(certified=False, wall_seconds_median=.6),
                     fixed=dict(wall_seconds_median=.2), forecast_fraction=1,
                     time_ratio=3, saved_wall_seconds=-.4,
                     heldout_event_difference=.2, heldout_success_difference=-.04,
                     full_budget_empirical_difference=.2)]
        result = summarize(rows)
        self.assertEqual(result["cases"], 2)
        self.assertEqual(result["certified_cases"], 1)
        self.assertEqual(result["early_stops"], 1)
        self.assertEqual(result["faster_cases"], 1)
        self.assertAlmostEqual(result["ratio_of_total_median_times"], 1.75)
        self.assertEqual(result["by_epsilon"]["0.5"]["certified_cases"], 0)

    def test_prefix_audits_and_execution_occur_after_planning_calls(self):
        calls = []
        case = dict(shape=(2, 3), obstacles=[], start=(0, 0), goal=(2, 0),
                    human_starts=[(0, 1)], human_goals=[(0, 1)], horizon=2,
                    factor=.1, max_scenarios=8, executions=16,
                    forecast_seed=19, execution_seed=71, input_sha256="0")

        def planner(method, **kwargs):
            calls.append((method, kwargs))
            n = kwargs.get("scenarios", 4)
            return dict(path=[(0, 0), (1, 0), (2, 0)], steps=2,
                        forecast_scenarios=n, forecast_expected_conflicts=0.,
                        certified=True, certificate_gap=0.,
                        stop_reason="certified", certificate_seconds=0.,
                        total_seconds=.001)

        class FakeModel:
            def __init__(self, *args):
                pass

            def simulate(self, count, horizon, **kwargs):
                calls.append(("simulate", kwargs))
                self.assert_reset = kwargs["reset_scenarios"]
                return types.SimpleNamespace(cells=np.full((count, horizon + 1, 1),
                                                           3, dtype=np.int32))

        module = types.SimpleNamespace(
            adaptive_plan=lambda **kw: planner("adaptive", **kw),
            fixed_budget_plan=lambda **kw: planner("fixed", **kw))
        with mock.patch.dict(sys.modules, {"risk_aware_dp.adaptive": module}), \
                mock.patch("risk_aware_dp.HumanForecaster", FakeModel):
            row = evaluate_case(case, .25, min_scenarios=2, repeats=2)
        self.assertEqual([call[0] for call in calls[:4]],
                         ["adaptive", "fixed", "fixed", "adaptive"])
        self.assertTrue(all(call[0] == "simulate" for call in calls[4:]))
        for _, kwargs in calls[:4]:
            self.assertEqual(kwargs["seed"], case["forecast_seed"])
            if "refinement" in kwargs:
                self.assertEqual(kwargs["refinement"], "full")
        self.assertTrue(row["prefix_verified"])
        self.assertEqual(row["forecast_fraction"], .5)
        self.assertEqual(row["adaptive"]["heldout_success_rate"], 1.)


if __name__ == "__main__":
    unittest.main()
