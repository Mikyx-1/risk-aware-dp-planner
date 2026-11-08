"""Validate the independent full-history reference and held-out evaluator."""
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import mock

import numpy as np

from benchmark_revisits import _encoded_events, full_visited_plan, main
from risk_aware_dp import counts_from_encoded, direct_events, prepare_layout
from test_no_revisit import optimum, routes


class RevisitBenchmarkTests(unittest.TestCase):
    def test_requested_reference_failure_returns_nonzero(self):
        primary = {
            'status': 'ok', 'counts_sha256': 'same-counts',
            'execution_sha256': 'same-executions',
            'path': [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]],
            'steps': 4, 'forecast_total_conflicts': 0,
            'path_revisits': 0, 'heldout_success_rate': 1.0,
            'heldout_mean_events': 0.0, 'planner_wall_seconds': 0.01,
            'peak_rss_bytes': 1000,
        }
        for failure in ('failed', 'timeout'):
            def worker(case, method, timeout):
                return {'status': failure} if method == 'full_visited' else dict(primary)

            with self.subTest(failure=failure), \
                    mock.patch('benchmark_revisits._prewarm'), \
                    mock.patch('benchmark_revisits._run', side_effect=worker), \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                status = main(['--sizes', '3', '--humans', '1', '--slacks', '0',
                               '--seeds', '0', '--families', 'open',
                               '--scenarios', '1', '--executions', '1',
                               '--full-reference', '--no-witness'])
            self.assertEqual(status, 1)

    def test_full_visited_reference_matches_exhaustive_route_and_ties(self):
        rng = np.random.default_rng(172)
        for shape in ((2, 3), (3, 3)):
            height, width = shape
            start, goal = (0, 0), (width - 1, height - 1)
            for trial in range(12):
                allowed = {(x, y) for y in range(height) for x in range(width)
                           if x == 0 or y == height - 1 or rng.random() > .25}
                horizon = height + width + 2
                forecast = rng.integers(0, (width, height),
                                       size=(7, 2, horizon + 1, 2))
                if trial % 3 == 0:
                    forecast[:] = (width - 1, 0)
                encoded = (forecast[..., 1] * width + forecast[..., 0]).transpose(0, 2, 1)
                layout = prepare_layout(shape, start, goal, allowed, horizon)
                counts = counts_from_encoded(encoded, layout)
                best = optimum(routes(start, goal, allowed, horizon, simple=True), forecast)
                actual = full_visited_plan(counts)
                with self.subTest(shape=shape, trial=trial):
                    self.assertEqual(actual['forecast_total_conflicts'], best[0])
                    self.assertEqual(actual['steps'], best[1])
                    self.assertEqual(actual['path'], best[3])

    def test_encoded_heldout_events_match_identity_preserving_direct_evaluation(self):
        rng = np.random.default_rng(971)
        for humans in (0, 1, 4):
            forecast = rng.integers(0, (4, 3), size=(11, humans, 10, 2), dtype=np.int32)
            encoded = (forecast[..., 1] * 4 + forecast[..., 0]).transpose(0, 2, 1)
            for path in ([(0, 0)], [(0, 0), (1, 0), (1, 1)],
                         [(0, 0), (1, 0), (0, 0), (0, 1), (1, 1)]):
                np.testing.assert_array_equal(_encoded_events(path, encoded, 4),
                                              direct_events(path, forecast))
        # Different humans at opposite endpoints do not form a swap.
        forecast = np.asarray([[[[0, 0], [0, 0]], [[1, 0], [1, 0]]]])
        encoded = forecast[..., 0].transpose(0, 2, 1)
        self.assertEqual(_encoded_events([(0, 0), (1, 0)], encoded, 2).tolist(), [1])


if __name__ == '__main__':
    unittest.main()
