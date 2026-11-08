"""Streaming forecasts preserve integer events and the complete RNG stream."""
import random
import shutil
import unittest
from unittest import mock

import numpy as np

from risk_aware_dp.compact import prepare_layout, plan_from_compact_counts
from risk_aware_dp.forecasting import HumanForecaster
from risk_aware_dp.planning import MOVES, plan_from_counts


@unittest.skipUnless(shutil.which("g++"), "Forecasting requires C++17 g++")
class StreamCountTests(unittest.TestCase):
    def assert_matches_materialized(self, model, start, goal, steps, wait=False,
                                    scenarios=31, seed=9, **kwargs):
        allowed = [(v % model.width, v // model.width)
                   for v in range(model.grid_size) if model.legal[v]]
        layout = prepare_layout((model.height, model.width), start, goal,
                                allowed_states=allowed, horizon=steps,
                                allow_wait=wait)
        full_rng = random.Random(seed)
        full_rng.getrandbits(32)  # Exercise an odd MT word boundary.
        full_rng.gauss(0, 1)  # Also retain the cached Gaussian.
        stream_rng = random.Random()
        stream_rng.setstate(full_rng.getstate())
        full = model.simulate(scenarios, steps, rng=full_rng, **kwargs)
        stream = model.simulate_counts(scenarios, steps, layout=layout,
                                      rng=stream_rng, **kwargs)
        dense = full.event_counts()
        # Dense edge counts are indexed by robot source; compact edge counts
        # by destination. Compare the same transition after changing indices.
        expected_vertex = np.zeros(layout.n_states, dtype=np.int64)
        expected_edge = np.zeros((layout.n_states, 4), dtype=np.int64)
        for t in range(1, steps + 1):
            for v in range(model.grid_size):
                node = layout.index(t, v)
                if node < 0:
                    continue
                expected_vertex[node] = dense.vertex[t, v]
                for action, (dx, dy) in enumerate(MOVES[:4]):
                    x, y = v % model.width - dx, v // model.width - dy
                    if 0 <= x < model.width and 0 <= y < model.height:
                        expected_edge[node, action] = dense.reverse_edge[
                            t, y * model.width + x, action]
        np.testing.assert_array_equal(stream.vertex, expected_vertex)
        np.testing.assert_array_equal(stream.reverse_edge, expected_edge)
        np.testing.assert_array_equal(stream.final_back_points, full.final_back_points[-1])
        np.testing.assert_array_equal(stream.final_order, full.order[-1, -1])
        self.assertEqual(stream.human_ids, full.human_ids)
        self.assertEqual(stream.consumed_uniforms, full.consumed_uniforms)
        self.assertEqual(stream_rng.getstate(), full_rng.getstate())
        reference = plan_from_counts(dense, start, goal, allowed, wait, steps)
        compact = plan_from_compact_counts(stream)
        for key in ("path", "steps", "forecast_total_conflicts", "forecast_expected_conflicts"):
            self.assertEqual(compact[key], reference[key])
        return stream

    def test_same_forecasts_histograms_routes_and_rng_for_both_action_sets(self):
        models = [
            (HumanForecaster((2, 2), [], [(0, 0)], [(1, 1)]), (0, 0), (1, 1), 8),
            (HumanForecaster((4, 5), [(2, 1), (2, 2)],
                             [(0, 0), (4, 0), (0, 3)],
                             [(4, 3), (0, 3), (4, 0)]), (0, 1), (4, 2), 11),
        ]
        for model, start, goal, steps in models:
            for wait in (False, True):
                for seed in (0, 19, 47):
                    with self.subTest(shape=(model.height, model.width), wait=wait, seed=seed):
                        self.assert_matches_materialized(
                            model, start, goal, steps, wait, seed=seed,
                            initial_order=list(reversed(range(model.humans))),
                            human_ids=[100 + h * 3 for h in range(model.humans)])

    def test_deterministic_head_on_event_is_preserved(self):
        model = HumanForecaster((1, 2), [], [(1, 0)], [(0, 0)])
        counts = self.assert_matches_materialized(model, (0, 0), (1, 0), 1)
        self.assertEqual(plan_from_compact_counts(counts)["forecast_total_conflicts"], 31)

    def test_zero_steps_excludes_time_zero_and_keeps_carryover(self):
        model = HumanForecaster((2, 2), [], [(0, 0)], [(1, 1)])
        counts = self.assert_matches_materialized(
            model, (0, 0), (0, 0), 0, initial_back_points=[2], initial_order=[0])
        self.assertEqual(counts.consumed_uniforms, 0)
        self.assertEqual(np.count_nonzero(counts.vertex), 0)

    def test_chunking_preserves_hidden_state_counts_and_rng(self):
        model = HumanForecaster((3, 4), [], [(0, 0), (3, 2)], [(3, 2), (0, 0)])
        layout = prepare_layout((3, 4), (0, 1), (3, 1), horizon=9)
        full_rng, split_rng = random.Random(17), random.Random(17)
        full = model.simulate_counts(23, 9, layout=layout, rng=full_rng)
        first = model.simulate_counts(7, 9, layout=layout, rng=split_rng)
        last = model.simulate_counts(
            16, 9, layout=layout, rng=split_rng,
            initial_back_points=first.final_back_points,
            initial_order=first.final_order)
        np.testing.assert_array_equal(first.vertex + last.vertex, full.vertex)
        np.testing.assert_array_equal(first.reverse_edge + last.reverse_edge, full.reverse_edge)
        np.testing.assert_array_equal(last.final_back_points, full.final_back_points)
        np.testing.assert_array_equal(last.final_order, full.final_order)
        self.assertEqual(first.consumed_uniforms + last.consumed_uniforms,
                         full.consumed_uniforms)
        self.assertEqual(split_rng.getstate(), full_rng.getstate())

    def test_streaming_allocates_no_forecast_or_order_history(self):
        model = HumanForecaster((3, 4), [], [(0, 0), (3, 2)], [(3, 2), (0, 0)])
        layout = prepare_layout((3, 4), (0, 1), (3, 1), horizon=9)
        forbidden = {(123, 10, 2), (123, 2)}
        original = np.empty

        def checked_empty(shape, *args, **kwargs):
            dims = (shape,) if isinstance(shape, int) else tuple(shape)
            self.assertNotIn(dims, forbidden)
            return original(shape, *args, **kwargs)

        with mock.patch("risk_aware_dp.forecasting.np.empty", side_effect=checked_empty):
            counts = model.simulate_counts(123, 9, layout=layout, rng=random.Random(8))
        self.assertFalse(hasattr(counts, "cells"))
        self.assertEqual(counts.final_order.shape, (2,))
        self.assertEqual(counts.final_back_points.shape, (2,))

    def test_layout_mismatch_is_rejected_without_consuming_rng(self):
        model = HumanForecaster((3, 4), [], [(0, 0)], [(3, 2)])
        layouts = [prepare_layout((3, 4), (0, 1), (3, 1), horizon=5),
                   prepare_layout((3, 5), (0, 1), (3, 1), horizon=9)]
        rng = random.Random(4)
        before = rng.getstate()
        for layout in layouts:
            with self.assertRaises(ValueError):
                model.simulate_counts(3, 9, layout=layout, rng=rng)
            self.assertEqual(rng.getstate(), before)


if __name__ == "__main__":
    unittest.main()
