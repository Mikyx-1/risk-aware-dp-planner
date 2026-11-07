"""Behavioral regressions for the repaired, separately identified MPRL."""
from collections import defaultdict
from types import SimpleNamespace
import random
import shutil
import unittest

import numpy as np

from comparison_workflow.mprl_repaired import RepairedMultiPathGenerator, install
from comparison_workflow._support.sim_fast import geometric_filter


class Grid:
    n_actions = 4

    def __init__(self, height=3, width=3, obstacles=()):
        self.height, self.width = height, width
        self.size = (height, width)
        self.able_state = {(x, y) for y in range(height) for x in range(width)} - set(obstacles)

    @staticmethod
    def get_state_action_space(state, action):
        dx, dy = ((0, -1), (0, 1), (-1, 0), (1, 0))[action]
        return state[0] + dx, state[1] + dy


def q_values(env, goal):
    return {state: {action: -sum(abs(a - b) for a, b in zip(successor, goal))
                   for action in range(4)
                   if (successor := env.get_state_action_space(state, action)) in env.able_state}
            for state in sorted(env.able_state)}


class RepairedGeneratorTests(unittest.TestCase):
    def setUp(self):
        state = random.getstate()
        self.addCleanup(random.setstate, state)

    def assert_candidates(self, generator, candidates):
        self.assertLessEqual(len(candidates), generator.N)
        for path, record in candidates.items():
            self.assertEqual(path[0], generator.s0)
            self.assertEqual(path[-1], generator.sg)
            self.assertEqual(len(record['actions']), len(path) - 1)
            self.assertLessEqual(len(path) - 1, generator.T)
            self.assertEqual(len(set(path)), len(path))
            self.assertTrue(all(point in generator.env.able_state for point in path))
            for state, action, successor in zip(path, record['actions'], path[1:]):
                self.assertEqual(generator.env.get_state_action_space(state, action), successor)

    def test_forced_anchor_action_is_used_once_even_at_a_later_anchor(self):
        env = Grid(2, 3)
        q = q_values(env, (2, 1))
        generator = RepairedMultiPathGenerator(env, q, (0, 0), (2, 1), T=3)
        generator.B_list = {(0, 0): [1], (0, 1): [3]}
        path, actions, cutoff = generator.greedy_policy((0, 0), Action=1)
        self.assertEqual(path, ((0, 0), (0, 1), (1, 1), (2, 1)))
        self.assertEqual(actions, (1, 3, 3))
        self.assertEqual(cutoff, -1)
        self.assertEqual(generator.B_list, {(0, 0): [1], (0, 1): [3]})

    def test_sparse_legal_rows_are_zero_initialized_and_illegal_actions_ignored(self):
        env = Grid(2, 2)
        q = {(0, 0): {0: 1000.0, 3: 2.0}}
        generator = RepairedMultiPathGenerator(env, q, (0, 0), (1, 1), T=2)
        path, actions, _ = generator.greedy_policy((0, 0))
        self.assertEqual(path, ((0, 0), (1, 0), (1, 1)))
        self.assertEqual(actions, (3, 1))
        self.assertEqual(q[(1, 0)], {1: 0.0, 2: 0.0})
        self.assertTrue(set(q) <= env.able_state)
        self.assertEqual(generator.diagnostics['initialized_q_states'], 1)
        self.assertIsNone(generator._apply_action((0, 0), 0))
        self.assertIsNone(generator._apply_action((-1, 0), 3))
        self.assertNotIn((-1, 0), q)

    def test_cycle_prefix_is_aligned_and_can_seed_a_complete_alternative(self):
        env = Grid(2, 2)
        q = {(0, 0): {3: 2.0, 1: 1.0}, (1, 0): {2: 3.0, 1: 0.0},
             (0, 1): {3: 2.0, 0: 0.0}, (1, 1): {0: 0.0, 2: 0.0}}
        generator = RepairedMultiPathGenerator(env, q, (0, 0), (1, 1), T=3)
        path, actions, _ = generator.greedy_policy((0, 0))
        self.assertEqual(path, ((0, 0), (1, 0)))
        self.assertEqual(actions, (3,))
        candidates = generator.generate_paths()
        self.assertIn(((0, 0), (0, 1), (1, 1)), candidates)
        self.assertNotIn(path, candidates)
        self.assert_candidates(generator, candidates)

    def test_exact_move_deadline_is_accepted_and_partial_base_is_rejected(self):
        env = Grid(1, 3)
        q = q_values(env, (2, 0))
        at_deadline = RepairedMultiPathGenerator(env, q, (0, 0), (2, 0), T=2)
        self.assertEqual(list(at_deadline.generate_paths()), [((0, 0), (1, 0), (2, 0))])
        too_late = RepairedMultiPathGenerator(env, q, (0, 0), (2, 0), T=1)
        self.assertEqual(too_late.generate_paths(), {})
        zero = RepairedMultiPathGenerator(env, q, (0, 0), (0, 0), T=0)
        self.assertEqual(zero.generate_paths(), {((0, 0),): {'actions': (), 'limit_t': -1}})

    def test_candidate_cap_and_exhaustion_keep_only_complete_unique_paths(self):
        env = Grid()
        for count in (1, 3, 2000):
            with self.subTest(count=count):
                generator = RepairedMultiPathGenerator(env, q_values(env, (2, 2)),
                                                       (0, 0), (2, 2), N=count, T=4)
                random.seed(73)
                candidates = generator.generate_paths()
                self.assertEqual(len(candidates), min(count, 6))
                self.assert_candidates(generator, candidates)
                if count == 1:
                    self.assertEqual(generator.diagnostics['attempted_rollouts'], 1)

    def test_suboptimal_frontier_survives_without_a_tied_greedy_child(self):
        env = Grid()
        q = {state: {action: -5.0 for action in row}
             for state, row in q_values(env, (2, 0)).items()}
        q[(0, 0)].update({3: 10.0, 1: 0.0})
        q[(1, 0)].update({3: 10.0, 1: 0.0})
        q[(0, 1)].update({3: 10.0, 1: 0.0})
        q[(1, 1)].update({0: 10.0, 3: 1.0, 1: 0.0})
        q[(2, 1)].update({0: 10.0, 1: 0.0})
        q[(0, 2)].update({3: 10.0})
        q[(1, 2)].update({3: 10.0})
        q[(2, 2)].update({0: 10.0})
        generator = RepairedMultiPathGenerator(env, q, (0, 0), (2, 0), N=30, T=6)
        candidates = generator.generate_paths()
        twice_deviated = ((0, 0), (0, 1), (1, 1), (2, 1), (2, 0))
        self.assertIn(twice_deviated, candidates)
        self.assert_candidates(generator, candidates)

    def test_interior_anchor_tied_and_suboptimal_lists_partition_at_tolerance(self):
        env = Grid()
        q = q_values(env, (2, 1))
        q[(1, 1)] = {0: .001, 1: 0.0, 2: -1.0, 3: .001}
        generator = RepairedMultiPathGenerator(env, q, (0, 1), (2, 1), T=4)
        path, actions = ((0, 1), (1, 1), (2, 1)), (3, 3)
        generator.update_lists(path, actions, -1)
        self.assertEqual(generator.B_list[(1, 1)], [0])
        generator.update_lists_suboptimal(path, actions, -1)
        self.assertEqual(generator.P_list[(1, 1)], [1])

    def test_failed_expansion_prefixes_are_not_recursively_enumerated(self):
        env = Grid(6, 6)
        q = {state: {action: 0.0 for action in row}
             for state, row in q_values(env, (5, 5)).items()}
        # Greedy follows a two-state cycle. Only alternatives along that
        # initial prefix may be attempted; failed children do not form work.
        generator = RepairedMultiPathGenerator(env, q, (0, 0), (5, 5), N=2000, T=30)
        self.assertEqual(generator.generate_paths(), {})
        self.assertLessEqual(generator.diagnostics['attempted_rollouts'], 4)

    def test_subgreedy_fallback_keeps_legal_nonreverse_actions(self):
        env = Grid(2, 3)
        q = q_values(env, (2, 1))
        q[(1, 0)] = {2: 10.0, 1: 1.0, 3: 1.0}
        generator = RepairedMultiPathGenerator(env, q, (0, 0), (2, 1), T=3)
        random.seed(2)
        path, actions, _ = generator.sub_greedy_policy((1, 0),
            Actions=(3,), Previous_path=((0, 0), (1, 0)))
        self.assertEqual(path[-1], (2, 1))
        self.assertNotEqual(actions[1], 2)

    def test_repeated_generation_discards_old_anchor_work(self):
        env = Grid()
        generator = RepairedMultiPathGenerator(env, q_values(env, (2, 2)),
                                               (0, 0), (2, 2), N=30, T=4)
        random.seed(9)
        expected = dict(generator.generate_paths())
        attempts = generator.diagnostics['attempted_rollouts']
        random.seed(9)
        self.assertEqual(generator.generate_paths(), expected)
        self.assertEqual(generator.diagnostics['attempted_rollouts'], attempts)


class RepairInstallationTests(unittest.TestCase):
    def setup_namespace(self, env):
        calls = []

        class Learner:
            def __init__(self):
                self.env = env
                self.legal_actions_cache = defaultdict(list,
                    {state: list(row) for state, row in q_values(env, (0, 0)).items()})

            def q_learning(self, *args):
                calls.append(args)
                return 'original learner result'

        namespace = {'MPRLQLearningAgent': Learner,
                     'safer_path': lambda paths, risk: paths[-1]}
        context = {}
        install(namespace, SimpleNamespace(start=(0, 0)), context)
        return namespace, context, calls

    def test_no_complete_candidate_is_explicit_and_transport_is_start_only(self):
        env = Grid(1, 3)
        namespace, context, _ = self.setup_namespace(env)
        generator = namespace['MultiPathGenerator'](env, q_values(env, (2, 0)),
                                                    (0, 0), (2, 0), T=1)
        self.assertEqual(generator.generate_paths(), {})
        self.assertTrue(context['mprl_no_complete_candidate'])
        self.assertEqual(context['mprl_repair_diagnostics']['candidate_count'], 0)
        self.assertEqual(namespace['safer_path']([], {}), [(0, 0)])
        self.assertNotIn('mprl_planning_failure', context)
        self.assertNotIn('mprl_failure_clock', context)
        paths = [[(0, 0)], [(0, 0), (1, 0)]]
        self.assertEqual(namespace['safer_path'](paths, {}), paths[-1])

    def test_until_goal_preflight_rejects_unreachable_without_calling_learner(self):
        env = Grid(1, 3, obstacles={(1, 0)})
        namespace, _, calls = self.setup_namespace(env)
        agent = namespace['MPRLQLearningAgent']()
        with self.assertRaisesRegex(ValueError, 'reachable goal'):
            agent.q_learning(start=(0, 0), goal=(2, 0))
        self.assertEqual(calls, [])

    def test_until_goal_preflight_preserves_learner_arguments_and_rng(self):
        env = Grid(1, 201)
        namespace, _, calls = self.setup_namespace(env)
        agent = namespace['MPRLQLearningAgent']()
        before = random.getstate()
        result = agent.q_learning(.7, .9, .7, (0, 0), (200, 0))
        self.assertEqual(result, 'original learner result')
        self.assertEqual(calls, [(.7, .9, .7, (0, 0), (200, 0))])
        self.assertEqual(random.getstate(), before)

    @unittest.skipUnless(shutil.which('g++'), 'Native source adapter requires g++')
    def test_native_training_q_rewards_and_numpy_rng_are_source_identical(self):
        from comparison_workflow.reference import load_definitions
        from comparison_workflow._support.accelerated_source import AcceleratedSource
        from comparison_workflow._support.q_learning_literal import q_learning_literal
        try:
            literal, repaired = load_definitions(), load_definitions()
        except (OSError, ValueError) as error:
            raise unittest.SkipTest(str(error))
        numpy_state = np.random.get_state()
        self.addCleanup(np.random.set_state, numpy_state)
        AcceleratedSource(repaired)
        install(repaired, SimpleNamespace(start=(0, 0)), {})
        env = literal['Env']((0, 0), (3, 3), set(), (4, 4))
        reference_agent = literal['MPRLQLearningAgent'](env, list(range(4)), 30)
        repaired_agent = repaired['MPRLQLearningAgent'](env, list(range(4)), 30)
        np.random.seed(312)
        expected = q_learning_literal(reference_agent, .7, .9, .7, (0, 0), (3, 3)).source_values()
        expected_rng = np.random.get_state()
        np.random.seed(312)
        actual = repaired_agent.q_learning(.7, .9, .7, (0, 0), (3, 3))
        self.assertEqual(actual, expected)
        actual_rng = np.random.get_state()
        self.assertEqual(actual_rng[0], expected_rng[0])
        np.testing.assert_array_equal(actual_rng[1], expected_rng[1])
        self.assertEqual(actual_rng[2:], expected_rng[2:])


class RepairedSIMTests(unittest.TestCase):
    def test_final_remaining_candidate_is_evaluated(self):
        env = Grid(2, 3)
        direct = [(0, 0), (1, 0), (2, 0)]
        detour = [(0, 0), (0, 1), (1, 1), (2, 1), (2, 0)]
        paths = [direct, detour]
        self.assertEqual(geometric_filter(env, paths, .2), [direct])
        self.assertEqual(geometric_filter(env, paths, .2, repaired=True), paths)

    def test_rectangular_border_does_not_treat_interior_column_as_an_edge(self):
        env = Grid(3, 5)
        interior = [(1, 1), (2, 1), (2, 2), (3, 2), (3, 1)]
        top_edge = [(1, 1), (1, 0), (2, 0), (3, 0), (3, 1)]
        paths = [interior, top_edge]
        self.assertEqual(geometric_filter(env, paths, .2)[0], interior)
        self.assertEqual(geometric_filter(env, paths, .2, repaired=True)[0], top_edge)

    def test_rectangular_right_edge_and_left_edge_receive_equal_preference(self):
        env = Grid(5, 3)
        right = [(1, 1), (2, 1), (2, 2), (2, 3), (1, 3)]
        left = [(1, 1), (0, 1), (0, 2), (0, 3), (1, 3)]
        self.assertEqual(geometric_filter(env, [right, left], .2), [left])
        self.assertEqual(geometric_filter(env, [right, left], .2, repaired=True), [right, left])

    def test_single_terminal_candidate_needs_no_similarity_encoding(self):
        self.assertEqual(geometric_filter(Grid(), [[(1, 1)]], repaired=True), [[(1, 1)]])


if __name__ == '__main__':
    unittest.main()
