"""Independent exact graph search checked against exhaustive routes and DP."""

import unittest

import numpy as np

from comparison_workflow.core import Problem
from comparison_workflow.exact_reference import solve
from risk_aware_dp.planning import direct_events, time_expanded_plan


def routes(problem, *, wait=False, no_revisits=False):
    def visit(path):
        if path[-1] == problem.goal:
            yield path
        elif len(path) <= problem.horizon:
            x, y = path[-1]
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)) + (((0, 0),) if wait else ()):
                cell = (x + dx, y + dy)
                if cell in problem.allowed_states and (not no_revisits or cell not in path):
                    yield from visit(path + [cell])
    return visit([problem.start])


def problem(shape=(3, 3), start=(0, 0), goal=(2, 2), horizon=6, obstacles=()):
    return Problem(shape, frozenset(obstacles), start, goal, ((0, 0),), ((0, 0),),
                   horizon=horizon, scenarios=5, episodes=1)


class ExactReferenceTests(unittest.TestCase):
    def test_matches_exhaustive_and_native_dp_on_dependent_forecasts(self):
        rng = np.random.default_rng(71)
        # Invalid human jumps are deliberate: only actual matching cardinal
        # reverse transitions can produce a head-on event on a legal route.
        forecasts = rng.integers(0, 3, size=(5, 2, 7, 2), dtype=np.int32)
        p = problem(obstacles=((1, 1),))
        for wait in (False, True):
            with self.subTest(wait=wait):
                expected = min((int(direct_events(route, forecasts).sum()), len(route) - 1)
                               for route in routes(p, wait=wait))
                actual = solve(p, forecasts, allow_wait=wait)
                dp = time_expanded_plan(forecasts, p.start, p.goal, p.shape,
                                        p.allowed_states, wait, p.horizon)
                self.assertEqual((actual['forecast_total_conflicts'], actual['steps']), expected)
                self.assertEqual((dp['forecast_total_conflicts'], dp['steps']), expected)
                self.assertEqual(int(direct_events(actual['path'], forecasts).sum()), expected[0])

    def test_zero_risk_prefers_earliest_goal_and_has_metrics(self):
        p = problem()
        forecasts = np.zeros((5, 1, 7, 2), dtype=np.int32)
        result = solve(p, forecasts)
        self.assertEqual(result['forecast_total_conflicts'], 0)
        self.assertEqual(result['steps'], 4)
        self.assertGreaterEqual(result['retained_states'], result['expanded_states'])
        self.assertGreater(result['peak_queue_states'], 0)
        self.assertGreaterEqual(result['total_seconds'], result['cost_build_seconds'])

    def test_reverse_edge_uses_same_human_identity_and_unsigned_coordinates(self):
        p = problem(shape=(2, 2), goal=(1, 0), horizon=1)
        # Humans trade list-position possibilities but neither individually
        # executes (1,0)->(0,0); independent identity prevents a phantom swap.
        forecasts = np.asarray([[[[1, 0], [1, 1]], [[0, 1], [0, 0]]]], dtype=np.uint8)
        self.assertEqual(solve(p, forecasts)['forecast_total_conflicts'], 0)
        forecasts = np.asarray([[[[1, 0], [0, 0]]]], dtype=np.uint8)
        self.assertEqual(solve(p, forecasts)['forecast_total_conflicts'], 1)

    def test_wait_contact_is_counted_once_and_goal_is_terminal(self):
        p = problem(shape=(1, 2), goal=(1, 0), horizon=3)
        forecasts = np.asarray([[[[1, 0], [0, 0], [1, 0], [1, 0]]]])
        result = solve(p, forecasts, allow_wait=True)
        self.assertEqual((result['forecast_total_conflicts'], result['steps']), (1, 1))
        self.assertEqual(result['path'], [(0, 0), (1, 0)])
        origin_goal = problem(shape=(1, 2), start=(0, 0), goal=(0, 0), horizon=3)
        result = solve(origin_goal, forecasts)
        self.assertEqual(result['forecast_total_conflicts'], 0)
        self.assertEqual(result['path'], [(0, 0)])

    def test_no_spatial_revisit_search_matches_exhaustive(self):
        p = problem(shape=(2, 3), goal=(2, 0), horizon=6)
        rng = np.random.default_rng(1)
        forecasts = np.zeros((4, 2, 7, 2), dtype=np.int32)
        forecasts[..., 0] = rng.integers(0, 3, size=(4, 2, 7))
        forecasts[..., 1] = rng.integers(0, 2, size=(4, 2, 7))
        expected = min((int(direct_events(route, forecasts).sum()), len(route) - 1)
                       for route in routes(p, no_revisits=True))
        actual = solve(p, forecasts, forbid_revisits=True)
        self.assertEqual((actual['forecast_total_conflicts'], actual['steps']), expected)
        self.assertEqual(len(actual['path']), len(set(actual['path'])))

    def test_temporal_revisit_can_strictly_improve_count(self):
        p = problem(shape=(2, 3), goal=(2, 0), horizon=4,
                    obstacles=((0, 1), (1, 1)))
        # The human departs through a branch at the terminal robot goal. The
        # robot can delay using a revisit; a spatial-simple route cannot do so.
        forecasts = np.asarray([[[[2, 0], [2, 0], [2, 0], [2, 1], [2, 1]]]])
        unrestricted = solve(p, forecasts)
        simple = solve(p, forecasts, forbid_revisits=True)
        self.assertEqual(unrestricted['forecast_total_conflicts'], 0)
        self.assertEqual(unrestricted['steps'], 4)
        self.assertEqual(simple['forecast_total_conflicts'], 1)

    def test_no_path_and_invalid_forecasts(self):
        forecasts = np.zeros((1, 1, 7, 2), dtype=np.int32)
        for p in (problem(obstacles=((1, 0), (0, 1))), problem(horizon=1)):
            with self.subTest(p=p), self.assertRaisesRegex(ValueError, 'No route'):
                solve(p, forecasts)
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            solve(problem(horizon=7), forecasts)
        with self.assertRaisesRegex(ValueError, 'integer'):
            solve(problem(), forecasts.astype(float) + 0.25)


if __name__ == '__main__':
    unittest.main()
