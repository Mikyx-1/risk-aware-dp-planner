"""Encoded histograms retain direct trajectory-event costs and human identity."""
import unittest

import numpy as np

from risk_aware_dp.forecasting import ForecastBatch
from risk_aware_dp.planning import MOVES, direct_events, forecast_counts, plan_from_counts


def batch_from_cells(cells, shape):
    cells = np.asarray(cells)
    humans = cells.shape[-1] if cells.ndim else 1
    order = np.broadcast_to(np.arange(humans), cells.shape).copy()
    back = np.full((len(cells), humans), -1, dtype=np.int32)
    return ForecastBatch(cells, order, back, shape[1], shape[0])


class EncodedHistogramTests(unittest.TestCase):
    def test_histograms_match_coordinate_counts_on_non_square_grid(self):
        rng = np.random.default_rng(27)
        shape = (3, 5)
        # Arbitrary states include jumps; only genuine cardinal reversals count.
        for dtype in (np.uint8, np.uint32, np.int32, np.int64):
            with self.subTest(dtype=dtype):
                cells = rng.integers(0, 15, size=(7, 6, 3)).astype(dtype)
                batch = batch_from_cells(cells, shape)
                encoded = batch.event_counts()
                coordinates = batch.coordinates().transpose(0, 2, 1, 3)
                expected = forecast_counts(coordinates, shape)
                np.testing.assert_array_equal(encoded.vertex, expected.vertex)
                np.testing.assert_array_equal(encoded.reverse_edge, expected.reverse_edge)
                self.assertEqual((encoded.n_scenarios, encoded.width, encoded.height),
                                 (7, 5, 3))

    def test_path_histogram_cost_matches_direct_events_including_wait(self):
        rng = np.random.default_rng(31)
        batch = batch_from_cells(rng.integers(0, 15, size=(13, 6, 4)), (3, 5))
        counts = batch.event_counts()
        coordinates = batch.coordinates().transpose(0, 2, 1, 3)
        for path in ([(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)],
                     [(0, 0), (0, 0), (1, 0), (1, 1), (2, 1)]):
            total = 0
            for t, (previous, current) in enumerate(zip(path, path[1:]), 1):
                source = previous[1] * 5 + previous[0]
                destination = current[1] * 5 + current[0]
                action = MOVES.index((current[0] - previous[0], current[1] - previous[1]))
                total += int(counts.vertex[t, destination])
                if action < 4:
                    total += int(counts.reverse_edge[t, source, action])
            self.assertEqual(total, int(direct_events(path, coordinates).sum()))

    def test_row_wrapping_is_not_a_cardinal_swap(self):
        # Encoded 4 -> 5 crosses a row boundary, not a single grid edge.
        batch = batch_from_cells(np.asarray([[[4], [5]]], dtype=np.uint8), (2, 5))
        self.assertEqual(int(batch.event_counts().reverse_edge.sum()), 0)
        real_swap = batch_from_cells(np.asarray([[[1], [0]]], dtype=np.uint8), (2, 5))
        self.assertEqual(int(real_swap.event_counts().reverse_edge[1, 0, 3]), 1)

    def test_zero_horizon_and_terminal_goal_have_no_collision_cost(self):
        batch = batch_from_cells(np.asarray([[[0]], [[0]]]), (1, 2))
        counts = batch.event_counts()
        self.assertEqual(counts.vertex.shape, (1, 2))
        self.assertEqual(int(counts.reverse_edge.sum()), 0)
        result = plan_from_counts(counts, (0, 0), (0, 0))
        self.assertEqual(result["path"], [(0, 0)])
        self.assertEqual(result["forecast_total_conflicts"], 0)

    def test_invalid_encoded_cells_and_dimensions_are_rejected(self):
        for cells in (np.empty((0, 2, 1), dtype=int),
                      np.empty((1, 0, 1), dtype=int),
                      np.empty((1, 2, 0), dtype=int),
                      np.asarray([[[-1], [0]]]),
                      np.asarray([[[0], [6]]]),
                      np.asarray([[[0.0], [1.0]]]),
                      np.asarray([[[False], [True]]])):
            with self.subTest(shape=cells.shape, dtype=cells.dtype), self.assertRaises(ValueError):
                batch_from_cells(cells, (2, 3)).event_counts()
        for shape in ((0, 3), (2, 3.5), (2**30, 2)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                batch_from_cells(np.asarray([[[0], [1]]]), shape).event_counts()


if __name__ == "__main__":
    unittest.main()
