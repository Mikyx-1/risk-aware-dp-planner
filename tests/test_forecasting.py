"""Self-contained checks for native forecasting and collision-event semantics."""
import random
import shutil
import unittest

import numpy as np

from risk_aware_dp.forecasting import HumanForecaster
from risk_aware_dp.planning import direct_events, forecast_counts


@unittest.skipUnless(shutil.which("g++"), "Forecasting requires a C++17 g++ compiler")
class ForecastingTests(unittest.TestCase):
    def test_adjacent_goal_is_deterministic_and_consumes_no_random_draws(self):
        model = HumanForecaster((3, 3), set(), [(0, 0)], [(1, 0)])
        rng = random.Random(5)
        before = rng.getstate()
        result = model.simulate(4, 5, rng=rng)
        expected = np.asarray([[(0, 0)] + [(1, 0)] * 5] * 4)[:, :, None, :]
        np.testing.assert_array_equal(result.coordinates(), expected)
        self.assertEqual(result.consumed_uniforms, 0)
        self.assertEqual(before, rng.getstate())

    def test_initially_completed_human_and_zero_horizon(self):
        model = HumanForecaster((2, 3), set(), [(1, 1)], [(1, 1)])
        for horizon in (0, 4):
            result = model.simulate(3, horizon, rng=random.Random(10))
            self.assertEqual(result.cells.shape, (3, horizon + 1, 1))
            np.testing.assert_array_equal(result.coordinates(),
                                         np.broadcast_to([1, 1], (3, horizon + 1, 1, 2)))
            self.assertEqual(result.consumed_uniforms, 0)

    def test_seeded_local_rng_repeats_without_changing_global_rngs(self):
        model = HumanForecaster((3, 3), set(), [(0, 0)], [(2, 2)])
        python_before = random.getstate()
        numpy_before = np.random.get_state()
        first = model.simulate(13, 8, rng=random.Random(32))
        second = model.simulate(13, 8, rng=random.Random(32))
        np.testing.assert_array_equal(first.cells, second.cells)
        np.testing.assert_array_equal(first.order, second.order)
        np.testing.assert_array_equal(first.final_back_points, second.final_back_points)
        self.assertEqual(first.consumed_uniforms, second.consumed_uniforms)
        self.assertEqual(python_before, random.getstate())
        numpy_after = np.random.get_state()
        self.assertEqual(numpy_before[0], numpy_after[0])
        np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
        self.assertEqual(numpy_before[2:], numpy_after[2:])

    def test_chunked_forecasts_preserve_hidden_state_and_rng_continuation(self):
        model = HumanForecaster((2, 2), set(), [(0, 0)], [(1, 1)])
        full_rng = random.Random(7)
        full = model.simulate(11, 6, rng=full_rng)
        chunk_rng = random.Random(7)
        first = model.simulate(4, 6, rng=chunk_rng)
        second = model.simulate(7, 6, rng=chunk_rng,
                                initial_back_points=first.final_back_points[-1],
                                initial_order=first.order[-1, -1])
        np.testing.assert_array_equal(np.concatenate([first.cells, second.cells]), full.cells)
        np.testing.assert_array_equal(np.concatenate([first.order, second.order]), full.order)
        np.testing.assert_array_equal(
            np.concatenate([first.final_back_points, second.final_back_points]),
            full.final_back_points)
        self.assertEqual(first.consumed_uniforms + second.consumed_uniforms,
                         full.consumed_uniforms)
        self.assertEqual(chunk_rng.getstate(), full_rng.getstate())

    def test_human_head_on_transition_has_edge_cost_without_vertex_contact(self):
        model = HumanForecaster((1, 2), set(), [(1, 0)], [(0, 0)])
        scenarios = model.simulate(5, 1, rng=random.Random(2)).coordinates().transpose(0, 2, 1, 3)
        robot = [(0, 0), (1, 0)]
        np.testing.assert_array_equal(direct_events(robot, scenarios), np.ones(5, dtype=int))
        counts = forecast_counts(scenarios, (1, 2))
        self.assertEqual(counts.vertex[1, 1], 0)
        self.assertEqual(counts.reverse_edge[1, 0, 3], 5)


if __name__ == "__main__":
    unittest.main()
