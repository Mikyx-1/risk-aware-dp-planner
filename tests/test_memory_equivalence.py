"""Independent end-to-end checks for the memory-saving public pipeline."""
import random
import shutil
import unittest

import numpy as np

from risk_aware_dp import plan
from risk_aware_dp.forecasting import HumanForecaster
from risk_aware_dp.planning import direct_events


@unittest.skipUnless(shutil.which("g++"), "Forecasting requires a C++17 g++ compiler")
class MemoryPipelineEquivalenceTests(unittest.TestCase):
    def test_dense_and_streamed_public_results_match_direct_trajectory_cost(self):
        """Exercise both deadline parities, waits, walls and forecast carryover."""
        for allow_wait in (False, True):
            for seed in (0, 19, 47):
                for slack in (0, 3):
                    with self.subTest(wait=allow_wait, seed=seed, slack=slack):
                        arguments = dict(
                            shape=(3, 5), obstacles={(1, 1), (3, 1)},
                            start=(0, 0), goal=(4, 2),
                            human_starts=[(0, 2), (4, 0), (2, 1)],
                            human_goals=[(4, 0), (0, 2), (2, 2)],
                            scenarios=19, horizon=6 + slack,
                            seed=seed, allow_wait=allow_wait,
                        )
                        dense = plan(**arguments, backend="dense")
                        streamed = plan(**arguments, backend="compact")
                        for key in ("path", "steps", "forecast_total_conflicts",
                                    "forecast_expected_conflicts"):
                            self.assertEqual(streamed[key], dense[key], key)
                        model = HumanForecaster(
                            arguments["shape"], arguments["obstacles"],
                            arguments["human_starts"], arguments["human_goals"],
                        )
                        forecasts = model.simulate(
                            arguments["scenarios"], arguments["horizon"],
                            rng=random.Random(seed),
                        ).coordinates().transpose(0, 2, 1, 3)
                        self.assertEqual(
                            int(direct_events(streamed["path"], forecasts).sum()),
                            streamed["forecast_total_conflicts"],
                        )

    def test_default_pipeline_matches_compact_with_immediate_terminal_goal(self):
        for horizon in (0, 4):
            with self.subTest(horizon=horizon):
                arguments = dict(
                    shape=(2, 3), obstacles=set(), start=(1, 0), goal=(1, 0),
                    human_starts=[(1, 0)], human_goals=[(2, 1)],
                    scenarios=7, horizon=horizon, seed=7,
                )
                original = random.getstate()
                default = plan(**arguments)
                compact = plan(**arguments, backend="compact")
                dense = plan(**arguments, backend="dense")
                self.assertEqual(random.getstate(), original)
                for result in (default, compact, dense):
                    self.assertEqual(result["path"], [(1, 0)])
                    self.assertEqual(result["steps"], 0)
                    self.assertEqual(result["forecast_total_conflicts"], 0)
                    self.assertEqual(result["forecast_expected_conflicts"], 0)


if __name__ == "__main__":
    unittest.main()
