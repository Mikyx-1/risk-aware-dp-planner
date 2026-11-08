"""Resumable streams retain the released protocol across arbitrary batches."""
import random
import shutil
import unittest

import numpy as np

from risk_aware_dp.compact import prepare_layout
from risk_aware_dp.forecasting import HumanForecaster


@unittest.skipUnless(shutil.which("g++"), "Forecasting requires C++17 g++")
class ForecastStreamTests(unittest.TestCase):
    def test_arbitrary_batches_match_materialized_prefix_and_rng(self):
        model = HumanForecaster((4, 5), [(2, 1), (2, 2)],
                                [(0, 0), (4, 0), (0, 3)],
                                [(4, 3), (0, 3), (4, 0)])
        for wait in (False, True):
            for seed in (0, 17):
                with self.subTest(wait=wait, seed=seed):
                    allowed = [(v % model.width, v // model.width)
                               for v in range(model.grid_size) if model.legal[v]]
                    layout = prepare_layout((4, 5), (0, 1), (4, 2), allowed,
                                            horizon=11, allow_wait=wait)
                    rng = random.Random(seed)
                    rng.getrandbits(32)
                    rng.gauss(0, 1)
                    reference_rng = random.Random()
                    reference_rng.setstate(rng.getstate())
                    kwargs = dict(initial_back_points=[5, 3, 10],
                                  initial_order=[2, 1, 0], human_ids=[11, 7, 23])
                    stream = model.stream_counts(layout=layout, rng=rng, **kwargs)
                    vertex = np.zeros(layout.n_states, dtype=np.int64)
                    edge = np.zeros((layout.n_states, 4), dtype=np.int64)
                    total = 0
                    for size in (1, 3, 2, 11):
                        counts = stream.draw(size)
                        total += size
                        vertex += counts.vertex
                        edge += counts.reverse_edge
                        # A fresh one-shot call is the authoritative prefix.
                        prefix_rng = random.Random()
                        prefix_rng.setstate(reference_rng.getstate())
                        prefix = model.simulate_counts(total, 11, layout=layout,
                                                       rng=prefix_rng, **kwargs)
                        np.testing.assert_array_equal(vertex, prefix.vertex)
                        np.testing.assert_array_equal(edge, prefix.reverse_edge)
                        np.testing.assert_array_equal(stream.final_back_points,
                                                      prefix.final_back_points)
                        np.testing.assert_array_equal(stream.final_order,
                                                      prefix.final_order)
                        self.assertEqual(stream.consumed_uniforms,
                                         prefix.consumed_uniforms)
                        self.assertEqual(stream.scenarios_consumed, total)
                        self.assertEqual(counts.human_ids, (11, 7, 23))
                        self.assertEqual(rng.getstate(), prefix_rng.getstate())

    def test_batch_metadata_and_initial_inputs_do_not_alias_stream_state(self):
        model = HumanForecaster((3, 4), [], [(0, 0), (3, 2)], [(3, 2), (0, 0)])
        layout = prepare_layout((3, 4), (0, 1), (3, 1), horizon=9)
        back = np.array([1, 10], dtype=np.int32)
        order = np.array([1, 0], dtype=np.int32)
        rng, reference_rng = random.Random(8), random.Random(8)
        stream = model.stream_counts(layout=layout, rng=rng,
                                     initial_back_points=back, initial_order=order)
        reference = model.simulate_counts(5, 9, layout=layout, rng=reference_rng,
                                          initial_back_points=back, initial_order=order)
        back[:] = -1
        order[:] = 0
        first = stream.draw(2)
        first.final_back_points[:] = -1
        first.final_order[:] = 0
        stream.final_back_points[:] = -1
        stream.final_order[:] = 0
        last = stream.draw(3)
        np.testing.assert_array_equal(first.vertex + last.vertex, reference.vertex)
        np.testing.assert_array_equal(first.reverse_edge + last.reverse_edge,
                                      reference.reverse_edge)
        self.assertEqual(rng.getstate(), reference_rng.getstate())

    def test_rejected_draw_does_not_advance_stream(self):
        model = HumanForecaster((2, 2), [], [(0, 0)], [(1, 1)])
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=4)
        rng = random.Random(4)
        stream = model.stream_counts(layout=layout, rng=rng)
        state = rng.getstate()
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    stream.draw(invalid)
                self.assertEqual(rng.getstate(), state)
                self.assertEqual(stream.scenarios_consumed, 0)
                self.assertEqual(stream.consumed_uniforms, 0)
                np.testing.assert_array_equal(stream.final_back_points, [-1])
                np.testing.assert_array_equal(stream.final_order, [0])

    def test_zero_horizon_preserves_carryover_without_consuming_randomness(self):
        model = HumanForecaster((2, 2), [], [(0, 0)], [(1, 1)])
        layout = prepare_layout((2, 2), (0, 0), (0, 0), horizon=0)
        rng = random.Random(19)
        before = rng.getstate()
        stream = model.stream_counts(layout=layout, rng=rng,
                                     initial_back_points=[2])
        for size in (3, 7):
            counts = stream.draw(size)
            self.assertEqual(np.count_nonzero(counts.vertex), 0)
            self.assertEqual(np.count_nonzero(counts.reverse_edge), 0)
        self.assertEqual(stream.scenarios_consumed, 10)
        self.assertEqual(stream.consumed_uniforms, 0)
        self.assertEqual(rng.getstate(), before)
        np.testing.assert_array_equal(stream.final_back_points, [2])

    def test_invalid_stream_layout_is_rejected_without_consuming_rng(self):
        model = HumanForecaster((2, 2), [], [(0, 0)], [(1, 1)])
        rng = random.Random(4)
        before = rng.getstate()
        with self.assertRaises(ValueError):
            model.stream_counts(layout=object(), rng=rng)
        other = prepare_layout((2, 3), (0, 0), (1, 1), horizon=4)
        with self.assertRaises(ValueError):
            model.stream_counts(layout=other, rng=rng)
        self.assertEqual(rng.getstate(), before)


if __name__ == "__main__":
    unittest.main()
