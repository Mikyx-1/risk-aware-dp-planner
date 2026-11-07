"""Small author-adapter checks; no warehouse training or benchmark study."""
import random
from pathlib import Path
import tempfile
import unittest

import numpy as np

from comparison_workflow.paper_baselines import (
    baseline_availability, run_baseline, _definitions, _namespace, _source,
)


class AuthorBaselineTests(unittest.TestCase):
    def setUp(self):
        self.problem = {'shape': (2, 3), 'obstacles': set(),
            'start': (0, 0), 'goal': (2, 0), 'human_starts': [(0, 1)],
            'human_goals': [(2, 1)], 'horizon': 4, 'episodes': 30}
        self.available = baseline_availability()

    def require(self, name):
        if not self.available[name]['available']:
            self.skipTest('Author source cache has not been installed: '+name)

    def assert_numpy_state_equal(self, a, b):
        self.assertEqual(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[2:], b[2:])

    def test_private_rng_and_reproducible_author_routes(self):
        # Include cached Gaussian values in both global generator states.
        original_py, original_np = random.getstate(), np.random.get_state()
        self.addCleanup(random.setstate, original_py)
        self.addCleanup(np.random.set_state, original_np)
        random.seed(193); random.gauss(0., 1.)
        np.random.seed(715); np.random.normal()
        before_py, before_np = random.getstate(), np.random.get_state()
        for name in ('astar', 'mdp', 'rrt'):
            with self.subTest(method=name):
                self.require(name)
                a = run_baseline(name, self.problem, seed=37)
                b = run_baseline(name, self.problem, seed=37)
                self.assertEqual(a['path'], b['path'])
                self.assertEqual(a['status'], 'planned')
                self.assertEqual(a['path'][0], self.problem['start'])
                self.assertEqual(a['path'][-1], self.problem['goal'])
                for source, target in zip(a['path'], a['path'][1:]):
                    self.assertEqual(abs(source[0]-target[0])+abs(source[1]-target[1]), 1)
                self.assertEqual(before_py, random.getstate())
                self.assert_numpy_state_equal(before_np, np.random.get_state())

    def test_cached_source_code_creates_fresh_classes_and_globals(self):
        self.require('astar')
        path = _source('astar')[0]
        first, second = _namespace(), _namespace()
        _definitions(path, first)
        first['AStarAgent'].trial_local_marker = object()
        first['trial_local_global'] = object()
        _definitions(path, second)
        self.assertIsNot(first['AStarAgent'], second['AStarAgent'])
        self.assertFalse(hasattr(second['AStarAgent'], 'trial_local_marker'))
        self.assertNotIn('trial_local_global', second)
        self.assertIs(second['AStarAgent'].a_star_search.__globals__, second)

    def test_over_budget_is_an_explicit_unrepaired_result(self):
        self.require('astar')
        problem = dict(self.problem, horizon=1)
        result = run_baseline('astar', problem, seed=37)
        self.assertEqual(result['status'], 'over_budget')
        self.assertEqual(result['source_planned_steps'], 2)
        self.assertEqual(len(result['path']), 3)
        self.assertTrue(result['source_reached_goal'])

    def test_no_path_is_not_replaced_with_another_planner(self):
        self.require('astar')
        problem = dict(self.problem, obstacles={(1, 0), (1, 1)})
        result = run_baseline('astar', problem, seed=37)
        self.assertEqual(result['status'], 'no_path')
        self.assertEqual(result['path'], [])
        self.assertFalse(result['source_reached_goal'])

    def test_source_hash_mismatch_is_rejected_before_execution(self):
        self.require('astar')
        source = Path(self.available['astar']['files'][-1]['local_path'])
        with tempfile.TemporaryDirectory() as temporary:
            changed = Path(temporary)/'a_star.py'
            changed.write_bytes(source.read_bytes()+b'\n# changed snapshot\n')
            problem = dict(self.problem, baseline_source_paths={'astar': str(changed)})
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                run_baseline('astar', problem, seed=37)

    def test_invalid_mdp_settings_restore_execution_rngs(self):
        self.require('mdp')
        before_py, before_np = random.getstate(), np.random.get_state()
        with self.assertRaisesRegex(ValueError, 'episode count'):
            run_baseline('mdp', dict(self.problem, episodes=0), seed=37)
        self.assertEqual(before_py, random.getstate())
        self.assert_numpy_state_equal(before_np, np.random.get_state())


if __name__ == '__main__':
    unittest.main()
