"""Compact storage preserves costs, deterministic routes and bounded slack size."""
import unittest
from unittest import mock

import numpy as np

from risk_aware_dp import compact
from risk_aware_dp.planning import MOVES, direct_events, forecast_counts, plan_from_counts


class CompactTests(unittest.TestCase):
    def assert_matches_dense(self, cells, shape, start, goal, allowed, horizon, wait):
        width = shape[1]
        xy = np.stack((cells % width, cells // width), axis=-1).transpose(0, 2, 1, 3)
        dense_counts = forecast_counts(xy, shape)
        try:
            expected = plan_from_counts(dense_counts, start, goal, allowed, wait, horizon)
        except ValueError:
            with self.assertRaises(ValueError):
                compact.prepare_layout(shape, start, goal, allowed, horizon, wait)
            return
        layout = compact.prepare_layout(shape, start, goal, allowed, horizon, wait)
        counts = compact.counts_from_encoded(cells, layout)
        actual = compact.plan_from_compact_counts(counts)
        for key in ('path', 'steps', 'forecast_total_conflicts', 'forecast_expected_conflicts'):
            self.assertEqual(actual[key], expected[key], key)
        self.assertEqual(int(direct_events(actual['path'], xy).sum()),
                         actual['forecast_total_conflicts'])
        # Destination-based compact swaps equal source-based dense swaps.
        for v in range(shape[0] * shape[1]):
            for t in range(1, horizon + 1):
                node = layout.index(t, v)
                if node < 0:
                    continue
                self.assertEqual(counts.vertex[node], dense_counts.vertex[t, v])
                for action, (dx, dy) in enumerate(MOVES[:4]):
                    sx, sy = v % width - dx, v // width - dy
                    if 0 <= sx < width and 0 <= sy < shape[0]:
                        self.assertEqual(counts.reverse_edge[node, action],
                                         dense_counts.reverse_edge[t, sy * width + sx, action])

    def test_random_obstacles_waits_and_deterministic_ties(self):
        rng = np.random.default_rng(61108)
        for shape in ((1, 2), (2, 3), (3, 5)):
            height, width = shape
            start, goal = (0, 0), (width - 1, height - 1)
            for trial in range(20):
                horizon = height + width + int(rng.integers(0, 6))
                allowed = {(x, y) for x in range(width) for y in range(height)
                           if rng.random() > .2} | {start, goal}
                cells = rng.integers(0, height * width, (7, horizon + 1, 3), dtype=np.int32)
                if trial % 4 == 0:
                    cells[:] = 0
                for wait in (False, True):
                    with self.subTest(shape=shape, trial=trial, wait=wait):
                        self.assert_matches_dense(cells, shape, start, goal,
                                                  allowed, horizon, wait)

    def test_python_fallback_preserves_native_counts_and_ties(self):
        rng = np.random.default_rng(39)
        cells = rng.integers(0, 12, (13, 10, 4), dtype=np.int32)
        for wait in (False, True):
            layout = compact.prepare_layout((3, 4), (0, 0), (3, 2), horizon=9,
                                             allow_wait=wait)
            counts = compact.counts_from_encoded(cells, layout)
            expected = compact.plan_from_compact_counts(counts)
            with mock.patch.object(compact, 'load_kernel', return_value=None):
                fallback = compact.counts_from_encoded(cells, layout)
                actual = compact.plan_from_compact_counts(fallback)
            np.testing.assert_array_equal(fallback.vertex, counts.vertex)
            np.testing.assert_array_equal(fallback.reverse_edge, counts.reverse_edge)
            self.assertEqual(actual['path'], expected['path'])
            self.assertEqual(actual['forecast_total_conflicts'], expected['forecast_total_conflicts'])

    def test_slack_bound_offsets_and_no_dense_time_lookup(self):
        for wait in (False, True):
            layout = compact.prepare_layout((9, 13), (0, 0), (12, 8), horizon=24,
                                             allow_wait=wait)
            slack = layout.horizon - int(layout.distance_start[layout.target])
            self.assertLessEqual(layout.n_states,
                                 9 * 13 * (slack // layout.stride + 1))
            indices = [layout.index(t, v) for v in range(9 * 13)
                       for t in range(layout.horizon + 1) if layout.index(t, v) >= 0]
            self.assertEqual(indices, list(range(layout.n_states)))
            for array in vars(layout).values():
                if isinstance(array, np.ndarray):
                    self.assertEqual(array.ndim, 1)
                    self.assertLessEqual(array.size, 9 * 13 + 1)

    def test_zero_humans_start_at_goal_and_impossible_deadline(self):
        cells = np.empty((2, 7, 0), dtype=np.int32)
        for wait in (False, True):
            self.assert_matches_dense(cells, (3, 3), (0, 0), (2, 2), None, 6, wait)
            self.assert_matches_dense(cells, (3, 3), (0, 0), (0, 0), None, 0, wait)
            with self.assertRaises(ValueError):
                compact.prepare_layout((3, 3), (0, 0), (2, 2), horizon=3,
                                       allow_wait=wait)

    def test_same_human_swaps_and_row_wrapping(self):
        for dtype in (np.uint8, np.uint32, np.int64):
            # At t=1, two different humans occupy opposite endpoints. Their
            # combined occupancy is not itself a same-human swap.
            cells = np.asarray([[[0, 1], [0, 1], [5, 4], [4, 5]]], dtype=dtype)
            self.assert_matches_dense(cells, (2, 5), (0, 0), (2, 0), None, 3, False)
        layout = compact.prepare_layout((2, 5), (0, 0), (2, 0), horizon=3)
        counts = compact.counts_from_encoded(np.asarray([[[4], [5], [5], [5]]]), layout)
        self.assertEqual(int(counts.reverse_edge.sum()), 0)

    def test_invalid_counts_and_modified_layout_rejected_before_native_call(self):
        layout = compact.prepare_layout((2, 3), (0, 0), (2, 1), horizon=4)
        counts = compact.counts_from_encoded(np.zeros((2, 5, 1), dtype=np.int32), layout)
        with mock.patch.object(compact, 'load_kernel', side_effect=AssertionError('native called')):
            counts.vertex[0] = -1
            with self.assertRaises(ValueError):
                compact.plan_from_compact_counts(counts)
            counts.vertex[0] = np.iinfo(np.int64).max
            with self.assertRaises(ValueError):
                compact.plan_from_compact_counts(counts)
            counts.vertex[0] = 0
            layout.offsets[-1] += 1
            with self.assertRaises(ValueError):
                compact.plan_from_compact_counts(counts)

    def test_modified_obstacles_cannot_leave_reachable_blocked_cells(self):
        layout = compact.prepare_layout((1, 3), (0, 0), (2, 0), horizon=2)
        counts = compact.counts_from_encoded(np.empty((1, 3, 0), dtype=np.int32), layout)
        layout.allowed[1] = 0
        with mock.patch.object(compact, 'load_kernel', side_effect=AssertionError('native called')):
            with self.assertRaisesRegex(ValueError, 'traversable'):
                compact.plan_from_compact_counts(counts)


if __name__ == '__main__':
    unittest.main()
