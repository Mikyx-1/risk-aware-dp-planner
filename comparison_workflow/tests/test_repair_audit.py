import unittest

import numpy as np

from comparison_workflow.core import Problem
from comparison_workflow.repair_audit import event_count, inspect_candidates, source_score


class ScorerAuditTests(unittest.TestCase):
    def test_marginal_product_can_invent_cross_human_reverse_edge(self):
        path = [(0, 0), (1, 0)]
        # Neither identity swaps with the robot or occupies its destination.
        h = np.array([[[[1, 0], [1, 1]], [[0, 1], [0, 0]]]])
        density = np.array([[0., 1., 1., 0.], [1., 0., 0., 1.]])
        self.assertEqual(event_count(path, h), 0)
        self.assertEqual(source_score(path, density, 2), 1.)

    def test_same_human_reverse_edge_is_counted(self):
        h = np.array([[[[1, 0], [0, 0]]]])
        self.assertEqual(event_count([(0, 0), (1, 0)], h), 1)

    def test_source_formula_matches_recovered_source_selection(self):
        from comparison_workflow.reference import load_definitions
        from comparison_workflow.core import isolated_rng
        try:
            source = load_definitions()
        except (OSError, ValueError) as error:
            self.skipTest(str(error))
        from types import SimpleNamespace
        # Unique minimum avoids any source tie-randomness ambiguity.
        paths = [[(0, 0), (1, 0), (1, 1)], [(0, 0), (0, 1), (1, 1)]]
        human_paths = [[(0, 0), (1, 0), (0, 0)], [(1, 1), (1, 0), (0, 0)]]
        risk = source['RiskCalculator'](human_paths, 2, 1).calculate_risk(SimpleNamespace(width=2, height=2))
        density = np.array([[risk[t].get((x, y), 0.) for y in range(2) for x in range(2)] for t in range(3)])
        expected = min(paths, key=lambda p: source_score(p, density, 2))
        with isolated_rng(1):
            self.assertEqual(source['safer_path'](paths, risk), expected)

    def test_incomplete_route_and_action_mismatch_are_separate(self):
        p = Problem((2, 3), frozenset(), (0, 0), (2, 0), ((0, 1),), ((2, 1),), horizon=2)
        paths = {((0, 0), (1, 0)): {'actions': (3, 3)},
                 ((0, 0), (1, 0), (2, 0)): {'actions': (3, 3)}}
        record, valid = inspect_candidates(paths, p)
        self.assertEqual(record['invalid_candidates'], 1)
        self.assertEqual(record['action_alignment_errors'], 1)
        self.assertEqual(len(valid), 1)


if __name__ == '__main__':
    unittest.main()
