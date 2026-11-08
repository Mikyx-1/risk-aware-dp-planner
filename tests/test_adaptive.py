"""Independent exhaustive checks for sequential DP regret certificates."""
import math
import shutil
import unittest
from contextlib import nullcontext
from unittest import mock

import numpy as np

from risk_aware_dp.adaptive import (
    PROTOCOL,
    adaptive_plan,
    confidence_bounds,
    fixed_budget_plan,
    gap_certificate,
    transition_mask,
    weighted_plan,
)
from risk_aware_dp.compact import CompactCounts, counts_from_encoded, prepare_layout
from risk_aware_dp.planning import MOVES


def terminal_paths(layout):
    """Enumerate spatial walks independently of the time-expanded recurrence."""
    start = (layout.source % layout.width, layout.source // layout.width)
    goal = (layout.target % layout.width, layout.target // layout.width)
    found = []

    def visit(path):
        if path[-1] == goal:
            found.append(path)
            return
        if len(path)-1 >= layout.horizon:
            return
        x, y = path[-1]
        for dx, dy in MOVES[:4]:
            nx, ny = x+dx, y+dy
            if (0 <= nx < layout.width and 0 <= ny < layout.height
                    and layout.allowed[ny*layout.width+nx]):
                visit(path+[(nx, ny)])

    visit([start])
    return found


def edges(layout, path):
    result = []
    for t, (a, b) in enumerate(zip(path, path[1:]), 1):
        action = MOVES[:4].index((b[0]-a[0], b[1]-a[1]))
        result.append((layout.index(t, b[1]*layout.width+b[0]), action))
    return result


def route_cost(layout, path, weights):
    return math.fsum(float(weights[node, action]) for node, action in edges(layout, path))


def brute_best(layout, paths, weights):
    # The solver's local equal-cost predecessor rule resolves earlier actions
    # last, equivalently comparing reversed action sequences lexicographically.
    return min(paths, key=lambda p: (
        route_cost(layout, p, weights), len(p),
        tuple(action for _, action in reversed(edges(layout, p)))))


class WeightedDPTests(unittest.TestCase):
    def test_matches_exhaustive_terminal_walks_with_negative_costs_and_revisits(self):
        layouts = [
            prepare_layout((2, 2), (0, 0), (1, 1), horizon=6),
            prepare_layout((2, 3), (0, 0), (2, 1), horizon=7),
            prepare_layout((3, 3), (0, 0), (2, 2),
                           [(x, y) for y in range(3) for x in range(3)
                            if (x, y) != (1, 1)], horizon=8),
        ]
        saw_revisit = False
        for index, layout in enumerate(layouts):
            paths = terminal_paths(layout)
            self.assertTrue(any(len(set(p)) < len(p) for p in paths))
            for seed in range(5):
                # Binary fractions avoid differing floating-point summation
                # orders becoming a purported deterministic tie discrepancy.
                weights = np.random.default_rng(seed).integers(
                    -8, 9, size=(layout.n_states, 4))/4.0
                expected = brute_best(layout, paths, weights)
                for python in (False, True):
                    with self.subTest(layout=index, seed=seed, python=python):
                        context = (mock.patch('risk_aware_dp.adaptive.load_kernel',
                                              return_value=None) if python
                                   else nullcontext())
                        with context:
                            path, cost = weighted_plan(layout, weights)
                        self.assertEqual(path, expected)
                        self.assertEqual(cost, route_cost(layout, expected, weights))
                        saw_revisit |= len(set(path)) < len(path)
        self.assertTrue(saw_revisit, 'Tests must exercise an optimal route that revisits')

    def test_native_and_python_ties_choose_earliest_and_same_actions(self):
        layout = prepare_layout((3, 3), (0, 0), (2, 2), horizon=8)
        paths = terminal_paths(layout)
        for value in (0.0, 1.0, -1.0):
            weights = np.full((layout.n_states, 4), value)
            expected = brute_best(layout, paths, weights)
            native = weighted_plan(layout, weights)
            with mock.patch('risk_aware_dp.adaptive.load_kernel', return_value=None):
                python = weighted_plan(layout, weights)
            self.assertEqual(native, python)
            self.assertEqual(native[0], expected)
            self.assertEqual(native[1], route_cost(layout, expected, weights))

    def test_transition_mask_contains_every_feasible_route_edge(self):
        layout = prepare_layout((2, 3), (0, 0), (2, 1), horizon=7)
        mask = transition_mask(layout)
        for path in terminal_paths(layout):
            for node, action in edges(layout, path):
                self.assertGreaterEqual(node, 0)
                self.assertTrue(mask[node, action])

    def test_weights_reject_invalid_shape_nonfinite_and_waiting(self):
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=4)
        for weights in (np.zeros((layout.n_states, 3)),
                        np.full((layout.n_states, 4), np.nan),
                        np.full((layout.n_states, 4), np.inf)):
            with self.assertRaises(ValueError):
                weighted_plan(layout, weights)
        wait_layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=4,
                                     allow_wait=True)
        with self.assertRaises(ValueError):
            weighted_plan(wait_layout, np.zeros((wait_layout.n_states, 4)))


class GapCertificateTests(unittest.TestCase):
    def test_gap_equals_exhaustive_interval_regret_with_shared_edge_cancellation(self):
        layout = prepare_layout((2, 3), (0, 0), (2, 1), horizon=7)
        paths = terminal_paths(layout)
        rng = np.random.default_rng(7211)
        lower = rng.integers(0, 5, size=(layout.n_states, 4))/4.0
        upper = lower+rng.integers(1, 9, size=lower.shape)/4.0
        for p in paths:
            p_edges = set(edges(layout, p))
            worst = max(
                math.fsum(float(upper[e]) for e in p_edges-set(edges(layout, q)))
                - math.fsum(float(lower[e]) for e in set(edges(layout, q))-p_edges)
                for q in paths)
            result = gap_certificate(layout, p, lower, upper)
            self.assertAlmostEqual(result['certificate_gap']-result['numerical_guard'],
                                   worst, places=11)
            self.assertLessEqual(result['certificate_gap'],
                                 result['uncancelled_gap']+1e-11)
            self.assertIn(result['challenger_path'], paths)

    def test_unique_route_cancels_all_transition_uncertainty(self):
        layout = prepare_layout((1, 4), (0, 0), (3, 0), horizon=3)
        paths = terminal_paths(layout)
        self.assertEqual(len(paths), 1)
        lower = np.zeros((layout.n_states, 4))
        upper = np.full_like(lower, 7.0)
        result = gap_certificate(layout, paths[0], lower, upper)
        self.assertAlmostEqual(result['certificate_gap'], result['numerical_guard'])
        self.assertAlmostEqual(result['uncancelled_gap']-result['numerical_guard'], 21.0)

    def test_simultaneous_valid_bands_cover_true_regret_for_every_route(self):
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=6)
        # Each row is one JOINT human scenario, retaining both stable human
        # identities over time. Temporal and inter-human events are correlated.
        support = np.array([
            [[1, 2], [0, 2], [2, 3], [3, 1], [1, 0], [0, 2], [2, 3]],
            [[3, 1], [1, 0], [0, 2], [2, 3], [3, 1], [1, 0], [0, 2]],
            [[0, 3], [1, 2], [3, 0], [2, 1], [0, 3], [1, 2], [3, 0]],
            [[2, 0], [3, 1], [1, 3], [0, 2], [2, 0], [3, 1], [1, 3]],
        ], dtype=np.int32)
        exact = counts_from_encoded(support, layout)
        mean = (exact.vertex[:, None]+exact.reverse_edge)/4.0
        paths = terminal_paths(layout)
        optimal = min(route_cost(layout, p, mean) for p in paths)
        saw_positive_regret = False
        for seed in range(3):
            width = np.random.default_rng(seed).random(mean.shape)/2
            lower, upper = np.maximum(0, mean-width), np.minimum(2, mean+width)
            for p in paths:
                regret = route_cost(layout, p, mean)-optimal
                saw_positive_regret |= regret > 0
                result = gap_certificate(layout, p, lower, upper)
                self.assertGreaterEqual(result['certificate_gap'], regret-1e-12)
        self.assertTrue(saw_positive_regret)

    def test_rejects_nonterminal_incomplete_overdeadline_and_out_of_grid_routes(self):
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=4)
        lower = np.zeros((layout.n_states, 4))
        upper = np.ones_like(lower)
        invalid = [[], [(0, 0)], [(1, 0), (1, 1)],
                   [(0, 0), (1, 1)],
                   [(0, 0), (1, 0), (1, 1), (0, 1), (1, 1)],
                   [(0, 0), (1, 0), (0, 0), (1, 0), (0, 0), (1, 0), (1, 1)]]
        for p in invalid:
            with self.subTest(path=p), self.assertRaises(ValueError):
                gap_certificate(layout, p, lower, upper)
        # These out-of-grid coordinates alias legal linear cell IDs unless
        # coordinate bounds are checked before the encoding step.
        alias = prepare_layout((2, 2), (1, 0), (1, 1), horizon=3)
        with self.assertRaises(ValueError):
            gap_certificate(alias, [(1, 0), (2, 0), (2, 1), (1, 1)],
                            np.zeros((alias.n_states, 4)),
                            np.ones((alias.n_states, 4)))


class ConfidenceBandTests(unittest.TestCase):
    def test_bands_are_bounded_nonvacuous_and_expand_for_more_checks(self):
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=4)
        n = 4096
        counts = CompactCounts(np.zeros(layout.n_states, dtype=np.int64),
                               np.zeros((layout.n_states, 4), dtype=np.int64),
                               n, layout, 0.0)
        q = np.zeros((layout.n_states, 4), dtype=np.int64)
        mask = transition_mask(layout)
        lower, upper = confidence_bounds(counts, q, 2, delta=.05, looks=1)
        lower_many, upper_many = confidence_bounds(counts, q, 2, delta=.05, looks=8)
        self.assertTrue(np.all(lower == 0))
        self.assertTrue(np.all(upper[mask] < .1))
        self.assertTrue(np.all(upper[mask] > 0))
        self.assertTrue(np.all(lower_many[mask] <= lower[mask]))
        self.assertTrue(np.all(upper_many[mask] > upper[mask]))
        counts.n_scenarios = 1
        lower_one, upper_one = confidence_bounds(counts, q, 2, delta=.05, looks=1)
        self.assertTrue(np.all(lower_one == 0))
        self.assertTrue(np.all(upper_one == 2))

    def test_invalid_transition_moments_are_rejected(self):
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=4)
        mask = transition_mask(layout)
        node, action = np.argwhere(mask)[0]
        counts = CompactCounts(np.zeros(layout.n_states, dtype=np.int64),
                               np.zeros((layout.n_states, 4), dtype=np.int64),
                               10, layout, 0.0)
        q = np.zeros((layout.n_states, 4), dtype=np.int64)
        counts.reverse_edge[node, action] = 10
        # Constant Y=1 requires Q=10; Q=0 contradicts Cauchy--Schwarz.
        with self.assertRaises(ValueError):
            confidence_bounds(counts, q, 1, delta=.05, looks=1)
        q[node, action] = 11
        with self.assertRaises(ValueError):
            confidence_bounds(counts, q, 1, delta=.05, looks=1)
        q[node, action] = 10
        lower, upper = confidence_bounds(counts, q, 1, delta=.05, looks=1)
        self.assertLessEqual(lower[node, action], 1)
        self.assertGreaterEqual(upper[node, action], 1)


@unittest.skipUnless(shutil.which('g++'), 'Forecasting requires C++17 g++')
class AdaptiveIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.problem = dict(shape=(3, 4), obstacles=[], start=(0, 1), goal=(3, 1),
                            human_starts=[(0, 0), (3, 2)],
                            human_goals=[(3, 2), (0, 0)], horizon=7, seed=23)

    def test_budget_cap_matches_fixed_reset_prefix_without_certifying_by_cap(self):
        adaptive = adaptive_plan(**self.problem, max_scenarios=17, min_scenarios=3,
                                 epsilon=0, delta=.05)
        fixed = fixed_budget_plan(**self.problem, scenarios=17)
        for key in ('path', 'steps', 'forecast_total_conflicts',
                    'forecast_expected_conflicts', 'protocol'):
            self.assertEqual(adaptive[key], fixed[key])
        self.assertEqual(adaptive['protocol'], PROTOCOL)
        self.assertEqual(adaptive['forecast_scenarios'], 17)
        self.assertEqual(adaptive['checkpoint_schedule'], [3, 6, 12, 17])
        self.assertEqual([c['scenarios'] for c in adaptive['checks']], [3, 6, 12, 17])
        self.assertFalse(adaptive['certified'])
        self.assertTrue(all(not c['certified'] for c in adaptive['checks']))
        self.assertEqual(adaptive['stop_reason'], 'budget_exhausted')
        self.assertGreater(adaptive['certificate_gap'], 0)

    def test_early_stop_streams_only_consumed_forecasts_without_materializing(self):
        from risk_aware_dp.forecasting import ForecastCountStream
        drawn = []
        original = ForecastCountStream.draw

        def recording_draw(stream, scenarios):
            drawn.append(scenarios)
            return original(stream, scenarios)

        with mock.patch('risk_aware_dp.forecasting.HumanForecaster.simulate',
                        side_effect=AssertionError('Full trajectory ensemble was materialized')):
            with mock.patch.object(ForecastCountStream, 'draw', recording_draw):
                adaptive = adaptive_plan(**self.problem, max_scenarios=100,
                                         min_scenarios=3, epsilon=100, delta=.05)
        self.assertEqual(drawn, [3])
        self.assertEqual(adaptive['forecast_scenarios'], 3)
        self.assertEqual(adaptive['stop_reason'], 'certified')
        self.assertTrue(adaptive['certified'])
        self.assertLessEqual(adaptive['certificate_gap'], adaptive['epsilon'])
        self.assertEqual(len(adaptive['checks']), 1)

    def test_invalid_parameters_and_no_route_rejected_before_forecasting(self):
        invalid = [dict(max_scenarios=0), dict(min_scenarios=0),
                   dict(min_scenarios=5, max_scenarios=4),
                   dict(max_scenarios=True), dict(min_scenarios=1.5),
                   dict(epsilon=-1), dict(epsilon=np.nan), dict(epsilon=np.inf),
                   dict(epsilon=True), dict(delta=0), dict(delta=1),
                   dict(delta=-.1), dict(delta=np.nan), dict(delta=True),
                   dict(horizon=-1), dict(start=(-1, 0))]
        with mock.patch('risk_aware_dp.forecasting.HumanForecaster.simulate_counts',
                        side_effect=AssertionError('Forecasting preceded validation')):
            for change in invalid:
                kwargs = dict(self.problem)
                kwargs.update(change)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    adaptive_plan(**kwargs)
            kwargs = dict(self.problem, shape=(3, 3), start=(0, 1), goal=(2, 1),
                          obstacles=[(1, 0), (1, 1), (1, 2)],
                          human_starts=[(0, 0)], human_goals=[(2, 2)])
            with self.assertRaises(ValueError):
                adaptive_plan(**kwargs)

    def test_start_at_goal_has_zero_regret_without_forecasts(self):
        kwargs = dict(self.problem, goal=self.problem['start'])
        with mock.patch('risk_aware_dp.forecasting.HumanForecaster.simulate_counts',
                        side_effect=AssertionError('Zero-step route needs no forecasts')):
            result = adaptive_plan(**kwargs, max_scenarios=17, min_scenarios=3,
                                   epsilon=0, delta=.05)
        self.assertEqual(result['path'], [self.problem['start']])
        self.assertEqual(result['steps'], 0)
        self.assertEqual(result['forecast_scenarios'], 0)
        self.assertEqual(result['certificate_gap'], 0)
        self.assertTrue(result['certified'])


if __name__ == '__main__':
    unittest.main()
