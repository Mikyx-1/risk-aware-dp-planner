"""Documented baseline failures stay visible without repairing author routes."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from comparison_workflow.mprl_failures import install_missing_q_guard


class MissingQGuardTests(unittest.TestCase):
    def setup_guard(self, *, missing=(1, 1), q=None, unrelated=False):
        class Generator:
            def __init__(self):
                self.Q = {(0, 0): {3: 1.}} if q is None else q

            def greedy_policy(self, current_state):
                if unrelated:
                    return {}['unrelated']
                return self.Q[current_state]

            def sub_greedy_policy(self, current_state):
                return self.Q[current_state]

            def generate_paths(self):
                return self.greedy_policy(missing)

        context = {}
        namespace = {'MultiPathGenerator': Generator,
                     'safer_path': lambda paths, risk: paths[0]}
        problem = SimpleNamespace(shape=(3, 3), obstacles={(1, 1)}, start=(0, 0))
        install_missing_q_guard(namespace, problem, context)
        return namespace, Generator(), context

    def test_missing_q_obstacle_is_recorded_without_mutating_q(self):
        namespace, generator, context = self.setup_guard()
        before = dict(generator.Q)
        with mock.patch('comparison_workflow.mprl_failures.time.time', return_value=12.), \
                mock.patch('comparison_workflow.mprl_failures.time.process_time', return_value=7.):
            self.assertEqual(generator.generate_paths(), {})
        self.assertEqual(generator.Q, before)
        self.assertEqual(context['mprl_failure_clock'], (12., 7.))
        self.assertEqual(context['mprl_planning_failure']['state_kind'], 'obstacle')
        self.assertEqual(namespace['safer_path']([], {}), [(0, 0)])

    def test_unvisited_and_out_of_bounds_coordinates_have_distinct_reasons(self):
        for state, expected in (((2, 2), 'unvisited_traversable'), ((-1, 0), 'out_of_bounds')):
            with self.subTest(state=state):
                _, generator, context = self.setup_guard(missing=state)
                self.assertEqual(generator.generate_paths(), {})
                self.assertEqual(context['mprl_planning_failure']['state_kind'], expected)

    def test_success_and_unrelated_errors_keep_original_behavior(self):
        namespace, generator, context = self.setup_guard(missing=(0, 0))
        self.assertEqual(generator.generate_paths(), {3: 1.})
        self.assertEqual(context, {})
        self.assertEqual(namespace['safer_path']([[(0, 0), (1, 0)]], {}), [(0, 0), (1, 0)])
        with self.assertRaises(IndexError):
            namespace['safer_path']([], {})
        _, generator, context = self.setup_guard(unrelated=True)
        with self.assertRaises(KeyError):
            generator.generate_paths()
        self.assertEqual(context, {})

    def test_failure_guard_changes_invalidate_baseline_cache(self):
        from comparison_workflow import engine
        from comparison_workflow.core import Problem
        problem = Problem((3, 3), frozenset(), (0, 0), (2, 2),
                          ((0, 2),), ((2, 0),), horizon=6, scenarios=2, episodes=1)
        base = SimpleNamespace(implementation_hashes=lambda source: {})
        original_digest = engine.digest
        def changed(path):
            return 'a' * 64 if Path(path).name == 'mprl_failures.py' else original_digest(path)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(engine, 'coverage', return_value={}):
            config = {'baseline_cache': directory, 'candidates': 2,
                      'mdp_backend': 'python', 'baseline_failures': 'record'}
            first = engine._trial_cache(problem, 7, config, base)
            with mock.patch.object(engine, 'digest', side_effect=changed):
                second = engine._trial_cache(problem, 7, config, base)
            self.assertNotEqual(first.key, second.key)


if __name__ == '__main__':
    unittest.main()
