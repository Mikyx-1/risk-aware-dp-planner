"""Protocol checks for the review-response experiments."""
import random
import unittest

import numpy as np

from comparison_workflow.core import Problem, derived_seed
from comparison_workflow.revision_study import (FAMILIES, bootstrap, choose,
    distances, outcomes, path_count, paused_execution, reset_worlds, scene, source_score)
from risk_aware_dp.planning import direct_events, forecast_counts


class RevisionStudyTests(unittest.TestCase):
    def test_all_generated_geometry_connected_and_endpoints_legal(self):
        for family in FAMILIES:
            for side in (12, 18):
                for density in (.02, .06):
                    for trial in range(20):
                        seed = derived_seed(20261108, f'{family}:{side}:{density}:{trial}')
                        geometry, length = scene(family, side, density, seed)
                        problem = Problem(**geometry, horizon=length+2)
                        self.assertIn(problem.start, problem.allowed_states)
                        self.assertIn(problem.goal, problem.allowed_states)
                        self.assertEqual(len(distances(problem.allowed_states, problem.goal)),
                                         len(problem.allowed_states))
                        self.assertEqual(len(problem.human_starts),
                                         max(1, round(density*len(problem.allowed_states))))

    def test_forecasts_are_nested_and_execution_ignores_prior_forecasts(self):
        problem = Problem(shape=(4, 4), obstacles=frozenset(), start=(0, 0), goal=(3, 3),
            human_starts=((3, 0), (0, 3)), human_goals=((0, 3), (3, 0)), horizon=8)
        before, _ = reset_worlds(problem, 8, 102)
        small, _ = reset_worlds(problem, 4, 101)
        large, _ = reset_worlds(problem, 32, 101)
        after, _ = reset_worlds(problem, 8, 102)
        np.testing.assert_array_equal(small, large[:4])
        np.testing.assert_array_equal(before, after)
        # Individual scenarios start from the same full hidden state: supplying
        # identical uniforms must produce the same result in every batch row.
        from comparison_workflow._support.forecast_fast import FastJointHumanForecaster
        model = FastJointHumanForecaster(problem.shape, problem.obstacles,
                                         problem.human_starts, problem.human_goals)
        uniforms = np.random.default_rng(33).random((1, 8, 2))
        batch = model.simulate(4, 8, uniforms=np.repeat(uniforms, 4, axis=0))
        for i in range(1, 4):
            np.testing.assert_array_equal(batch.cells[0], batch.cells[i])
            np.testing.assert_array_equal(batch.order[0], batch.order[i])

    def test_count_and_source_score_match_direct_and_released_formula(self):
        from comparison_workflow.reference import load_definitions
        problem = Problem(shape=(3, 3), obstacles=frozenset(), start=(0, 1), goal=(2, 1),
            human_starts=((2, 0), (1, 2)), human_goals=((0, 2), (1, 0)), horizon=4)
        forecasts, _ = reset_worlds(problem, 32, 919)
        counts = forecast_counts(forecasts, problem.shape)
        pool = [[(0, 1), (1, 1), (2, 1)],
                [(0, 1), (0, 0), (1, 0), (2, 0), (2, 1)],
                [(0, 1), (0, 2), (1, 2), (2, 2), (2, 1)]]
        risk = {t: {(x, y): float(counts.vertex[t, y*3+x])/32
                for x in range(3) for y in range(3)} for t in range(5)}
        expected = []
        for path in pool:
            value = 0.
            for i in range(len(path)):
                value += risk[i][path[i]]
                if i+1 < len(path):
                    value += risk[i][path[i+1]]*risk[i+1][path[i]]
            self.assertEqual(source_score(path, counts), value)
            self.assertEqual(path_count(path, counts), int(direct_events(path, forecasts).sum()))
            expected.append(value)
        state = random.getstate()
        try:
            random.seed(44)
            selected = load_definitions()['safer_path'](pool, risk)
            self.assertEqual(selected, choose(pool, counts, source=True, seed=44))
        finally:
            random.setstate(state)

    def test_joint_pause_preserves_legal_moves_and_initial_state(self):
        problem = Problem(shape=(3, 3), obstacles=frozenset(), start=(0, 0), goal=(2, 2),
            human_starts=((2, 0),), human_goals=((0, 2),), horizon=8)
        future, _ = reset_worlds(problem, 8, 21)
        paused = paused_execution(future, 333)
        np.testing.assert_array_equal(paused[:, :, 0], future[:, :, 0])
        self.assertTrue(np.all(np.abs(np.diff(paused, axis=2)).sum(axis=-1) <= 1))
        np.testing.assert_array_equal(paused, paused_execution(future, 333))

    def test_failures_stay_in_success_denominator(self):
        problem = Problem(shape=(1, 2), obstacles=frozenset(), start=(0, 0), goal=(1, 0),
            human_starts=((1, 0),), human_goals=((0, 0),), horizon=1)
        execution = np.array([[[[1, 0], [0, 0]]]])
        self.assertEqual(outcomes(None, problem, execution)['collision_free_success'], 0)
        reached = outcomes([(0, 0), (1, 0)], problem, execution)
        self.assertEqual(reached['completion'], 1)
        self.assertEqual(reached['events'], 1)
        self.assertEqual(reached['collision_free_success'], 0)

    def test_cluster_bootstrap_does_not_count_repeated_sweeps_as_new_clusters(self):
        rows = []
        for cluster, success in [('a', 1.), ('b', 0.)]:
            row = dict(cluster=cluster, family='rooms', side=12, density=.06,
                       outcomes={'0.1': {'dp': {'collision_free_success': success},
                                         'mprl_reset': {'collision_free_success': 0.}}})
            rows.extend([row]*4)
        result = bootstrap(rows, 'collision_free_success', n=100)
        self.assertEqual(result['clusters'], 2)
        self.assertEqual(result['difference'], .5)


if __name__ == '__main__':
    unittest.main()
