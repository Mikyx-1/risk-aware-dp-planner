"""Tests for exact-population audit arithmetic and unfiltered histories."""
from fractions import Fraction
import unittest

from audit_adaptive import cases, prepare_case, run_audit


class AdaptiveAuditTests(unittest.TestCase):
    def test_known_stationary_population_optima_and_revisit_case(self):
        strong, near, correlated = [prepare_case(case) for case in cases()]
        self.assertEqual(strong['optimum'], Fraction(1, 5))
        self.assertEqual(near['optimum'], Fraction(12, 25))
        self.assertEqual(strong['summary']['feasible_terminal_routes'], 2)
        self.assertGreater(near['summary']['routes_with_spatial_revisit'], 0)
        self.assertGreater(Fraction(correlated['summary']['exact_largest_route_regret']), 0)
        for prepared in (strong, near, correlated):
            self.assertTrue(prepared['summary']['population_dp_matches_exhaustive_rational_cost'])
            self.assertTrue(prepared['summary']['every_route_histogram_matches_direct_events'])

    def test_all_seeds_and_checks_retained_and_stopping_outcomes_recomputed(self):
        audit = run_audit(seeds=3, minimum=8, maximum=32, epsilons=(0, 20), base_seed=19)
        self.assertEqual(audit['summary']['case_seed_runs'], 9)
        self.assertEqual(audit['summary']['scheduled_checks'], 27)
        self.assertTrue(audit['design']['no_seeds_or_outcomes_filtered'])
        self.assertTrue(audit['design']['checks_after_policy_stop_are_audit_only'])
        for case in audit['cases']:
            self.assertEqual([record['seed_index'] for record in case['records']], [0, 1, 2])
            for record in case['records']:
                self.assertEqual([check['scenarios'] for check in record['checks']], [8, 16, 32])
                for outcome in record['outcomes']:
                    stop = next((check for check in record['checks']
                                 if check['certificate_gap'] <= outcome['epsilon']),
                                record['checks'][-1])
                    self.assertEqual(outcome['scenarios_consumed'], stop['scenarios'])
                    self.assertEqual(outcome['true_regret'], stop['true_regret'])
                    self.assertEqual(outcome['certificate_gap'], stop['certificate_gap'])
                    self.assertEqual(outcome['certified'], stop['certificate_gap'] <= outcome['epsilon'])
                self.assertFalse(record['outcomes'][0]['certified'])
                self.assertEqual(record['outcomes'][0]['scenarios_consumed'], 32)
                self.assertTrue(record['outcomes'][1]['certified'])
                self.assertEqual(record['outcomes'][1]['scenarios_consumed'], 8)
            self.assertEqual(case['checks_with_gap_undercoverage'], 0)

    def test_exact_same_design_is_reproducible(self):
        kwargs = dict(seeds=2, minimum=4, maximum=8, epsilons=(.1,))
        self.assertEqual(run_audit(**kwargs), run_audit(**kwargs))

    def test_invalid_design_rejected(self):
        for kwargs in (dict(seeds=0), dict(seeds=True), dict(minimum=0),
                       dict(minimum=5, maximum=4), dict(delta=0), dict(delta=1),
                       dict(epsilons=()), dict(epsilons=(-1,))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_audit(**kwargs)


if __name__ == '__main__':
    unittest.main()
