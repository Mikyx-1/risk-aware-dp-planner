"""Adversarial equivalence and coverage checks for lazy KL refinement."""
from fractions import Fraction
import unittest
from unittest import mock

import numpy as np

from audit_adaptive import cases, path_edges, prepare_case
from risk_aware_dp import adaptive
from risk_aware_dp.compact import CompactCounts, prepare_layout


def counts_from_multiplicities(prepared, multiplicities):
    layout = prepared['layout']
    counts = CompactCounts(np.tensordot(multiplicities, prepared['vertex'], axes=1),
                           np.tensordot(multiplicities, prepared['edge'], axes=1),
                           int(sum(multiplicities)), layout, 0.0)
    q = np.tensordot(multiplicities, prepared['q'], axes=1)
    return counts, q


class LazyCertificateTests(unittest.TestCase):
    def test_full_refinement_matches_full_kl_gap_for_every_incumbent(self):
        for case_index, case in enumerate(cases()):
            prepared = prepare_case(case)
            layout = prepared['layout']
            mask = adaptive.transition_mask(layout)
            for n in (1, 7, 32, 512):
                rng = np.random.default_rng(case_index*1000+n)
                multiplicities = rng.multinomial(n, [float(p) for p in case['probabilities']])
                counts, q = counts_from_multiplicities(prepared, multiplicities)
                lower, upper = adaptive.confidence_bounds(
                    counts, q, case['support'].shape[-1], delta=.05, looks=5, mask=mask)
                for path in prepared['exact_costs']:
                    with self.subTest(case=case['name'], scenarios=n, path=path):
                        full = adaptive.gap_certificate(layout, list(path), lower, upper)
                        lazy = adaptive._lazy_gap_certificate(
                            counts, q, case['support'].shape[-1], list(path),
                            delta=.05, looks=5, mask=mask, epsilon=-1)
                        # Guards may depend on unrefined outer interval maxima;
                        # compare the actual interval regret as well as guarded gaps.
                        self.assertAlmostEqual(lazy['certificate_gap']-lazy['numerical_guard'],
                                               full['certificate_gap']-full['numerical_guard'], places=10)
                        self.assertAlmostEqual(lazy['certificate_gap'], full['certificate_gap'], places=9)
                        self.assertLessEqual(lazy['kl_refined_transitions'], int(mask.sum()))

    def test_early_refinement_is_conservative_and_covers_exact_population_regret(self):
        for case in cases():
            prepared = prepare_case(case)
            layout = prepared['layout']
            mask = adaptive.transition_mask(layout)
            # A deterministic empirical sample matching the exact population
            # makes simultaneous coverage known, rather than merely probable.
            multiplicities = np.array([int(p*1000) for p in case['probabilities']])
            counts, q = counts_from_multiplicities(prepared, multiplicities)
            lower, upper = adaptive.confidence_bounds(
                counts, q, case['support'].shape[-1], delta=.05, looks=8, mask=mask)
            self.assertTrue(np.all(lower[mask] <= prepared['mean'][mask]))
            self.assertTrue(np.all(prepared['mean'][mask] <= upper[mask]))
            for path, exact_cost in prepared['exact_costs'].items():
                regret = float(exact_cost-prepared['optimum'])
                full = adaptive.gap_certificate(layout, list(path), lower, upper)
                for epsilon in (full['certificate_gap']/2, full['certificate_gap']*2, 100):
                    with self.subTest(case=case['name'], path=path, epsilon=epsilon):
                        lazy = adaptive._lazy_gap_certificate(
                            counts, q, case['support'].shape[-1], list(path),
                            delta=.05, looks=8, mask=mask, epsilon=epsilon)
                        self.assertGreaterEqual(lazy['certificate_gap']+1e-10,
                                                full['certificate_gap'])
                        self.assertGreaterEqual(lazy['certificate_gap']+1e-12, regret)
                        if lazy['certificate_gap'] <= epsilon:
                            self.assertLessEqual(regret, epsilon+1e-12)

    def test_zero_observations_do_not_certify_suboptimal_tied_route(self):
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=2)
        # With probability .96 the stationary human is at the robot source,
        # so both terminal routes see no events. Rare worlds distinguish them.
        support = np.array([[[0]]*3, [[1]]*3, [[2]]*3], dtype=np.int32)
        probabilities = (Fraction(96, 100), Fraction(3, 100), Fraction(1, 100))
        case = dict(name='rare_stationary_hazard', shape=(2, 2), start=(0, 0),
                    goal=(1, 1), horizon=2, support=support, probabilities=probabilities)
        prepared = prepare_case(case)
        counts, q = counts_from_multiplicities(prepared, np.array([32, 0, 0]))
        selected, _ = adaptive.weighted_plan(layout, np.zeros((layout.n_states, 4)))
        regret = float(prepared['exact_costs'][tuple(selected)]-prepared['optimum'])
        self.assertAlmostEqual(regret, .02)
        mask = adaptive.transition_mask(layout)
        lower, upper = adaptive.confidence_bounds(counts, q, 1, delta=.05, looks=8, mask=mask)
        self.assertTrue(np.all(lower[mask] <= prepared['mean'][mask]))
        self.assertTrue(np.all(prepared['mean'][mask] <= upper[mask]))
        lazy = adaptive._lazy_gap_certificate(counts, q, 1, selected, delta=.05,
                                               looks=8, mask=mask, epsilon=.01)
        self.assertGreaterEqual(lazy['certificate_gap'], regret)
        self.assertGreater(lazy['certificate_gap'], .01)

    def test_kl_inversion_only_receives_new_chosen_path_edges(self):
        layout = prepare_layout((6, 6), (0, 0), (5, 5), horizon=12)
        counts = CompactCounts(np.zeros(layout.n_states, dtype=np.int64),
                               np.zeros((layout.n_states, 4), dtype=np.int64),
                               4096, layout, 0.0)
        q = np.zeros((layout.n_states, 4), dtype=np.int64)
        mask = adaptive.transition_mask(layout)
        path, _ = adaptive.weighted_plan(layout, np.zeros_like(q, dtype=float))
        inversions, chosen_edges = [], set(path_edges(layout, path))
        original_kl, original_dp = adaptive._kl_bounds, adaptive.weighted_plan

        def record_kl(mean, *args, **kwargs):
            inversions.append(int(np.asarray(mean).size))
            return original_kl(mean, *args, **kwargs)

        def record_dp(current_layout, weights):
            result = original_dp(current_layout, weights)
            chosen_edges.update(path_edges(current_layout, result[0]))
            return result

        with mock.patch.object(adaptive, '_kl_bounds', side_effect=record_kl):
            with mock.patch.object(adaptive, 'weighted_plan', side_effect=record_dp):
                result = adaptive._lazy_gap_certificate(counts, q, 1, path,
                                                         delta=.05, looks=8,
                                                         mask=mask, epsilon=-1)
        self.assertTrue(inversions)
        self.assertEqual(sum(inversions), result['kl_refined_transitions'])
        self.assertLess(result['kl_refined_transitions'], int(mask.sum()))
        self.assertLessEqual(result['kl_refined_transitions'], len(chosen_edges))
        self.assertTrue(all(size <= 2*layout.horizon for size in inversions))

    def test_python_and_native_lazy_refinement_give_same_gap(self):
        case = cases()[2]
        prepared = prepare_case(case)
        layout = prepared['layout']
        mask = adaptive.transition_mask(layout)
        counts, q = counts_from_multiplicities(prepared, np.array([13, 19, 7, 25]))
        path = list(next(iter(prepared['exact_costs'])))
        native = adaptive._lazy_gap_certificate(counts, q, 2, path, delta=.05,
                                                 looks=5, mask=mask, epsilon=-1)
        with mock.patch.object(adaptive, 'load_kernel', return_value=None):
            python = adaptive._lazy_gap_certificate(counts, q, 2, path, delta=.05,
                                                     looks=5, mask=mask, epsilon=-1)
        self.assertAlmostEqual(native['certificate_gap'], python['certificate_gap'], places=10)
        self.assertEqual(native['kl_refined_transitions'], python['kl_refined_transitions'])

    def test_public_lazy_and_full_modes_stop_at_same_forecast_prefix(self):
        problem = dict(shape=(2, 2), obstacles=[], start=(0, 0), goal=(1, 1),
                       human_starts=[(1, 0)], human_goals=[(1, 0)], horizon=2,
                       max_scenarios=256, min_scenarios=8, delta=.05, seed=7)
        for epsilon in (0, .1, 1):
            with self.subTest(epsilon=epsilon):
                full = adaptive.adaptive_plan(**problem, epsilon=epsilon, refinement='full')
                lazy = adaptive.adaptive_plan(**problem, epsilon=epsilon, refinement='lazy')
                for field in ('path', 'steps', 'forecast_total_conflicts',
                              'forecast_scenarios', 'certified', 'stop_reason'):
                    self.assertEqual(full[field], lazy[field])
                self.assertGreaterEqual(lazy['certificate_gap']+1e-10, full['certificate_gap'])


if __name__ == '__main__':
    unittest.main()
