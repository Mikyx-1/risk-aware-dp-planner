"""Native MPRL learning preserves the released, uncapped source episodes."""
import random
import shutil
import unittest

import numpy as np

from comparison_workflow.reference import load_definitions
from comparison_workflow._support.q_learning_literal import q_learning_literal


@unittest.skipUnless(shutil.which('g++'), 'Native MPRL learning requires g++')
class MprlQLearningParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            load_definitions()
        except (OSError, ValueError) as error:
            raise unittest.SkipTest(f'Author sources unavailable: {error}')

    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())

    def assert_numpy_state_equal(self, expected, actual):
        self.assertEqual(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertEqual(expected[2:4], actual[2:4])
        np.testing.assert_array_equal(
            np.asarray([expected[4]], dtype=np.float64).view(np.uint64),
            np.asarray([actual[4]], dtype=np.float64).view(np.uint64))

    def compare(self, *, seed=124, episodes=20, actions=(0, 1, 2, 3),
                epsilon=.7, alpha=.7, gamma=.9, shape=(5, 6),
                obstacles=((2, 0), (2, 1), (2, 3)),
                start=(0, 0), goal=(5, 4)):
        # Load fresh, unpatched definitions: using the accelerated entry point
        # as the oracle would miss a shared implementation error.
        source = load_definitions()
        env = source['Env'](start, goal, set(obstacles), shape)
        agent = source['MPRLQLearningAgent'](env, list(actions), episodes)
        random.seed(seed)
        random.gauss(0., 1.)
        np.random.seed(seed)
        np.random.normal()  # Retain and compare the legacy Gaussian cache.
        python_before = random.getstate()
        numpy_before = np.random.get_state()

        original_step = env.step
        source_steps = []
        current_steps = 0

        def counted_step(state, action, tag='train'):
            nonlocal current_steps
            value = original_step(state, action, tag)
            current_steps += 1
            if value[0] == goal:
                source_steps.append(current_steps)
                current_steps = 0
            return value

        env.step = counted_step
        try:
            expected_q, expected_rewards = agent.q_learning(
                alpha, gamma, epsilon, start, goal)
        finally:
            env.step = original_step
        if start == goal:
            source_steps = [0] * episodes
        self.assertEqual(len(source_steps), episodes)
        numpy_after_source = np.random.get_state()
        self.assertEqual(random.getstate(), python_before)

        np.random.set_state(numpy_before)
        result = q_learning_literal(agent, alpha, gamma, epsilon, start, goal)
        self.assertEqual(list(result.Q), list(expected_q))
        for state, expected_actions in expected_q.items():
            self.assertEqual(list(result.Q[state]), list(expected_actions))
            np.testing.assert_array_equal(
                np.asarray(list(result.Q[state].values()), dtype=np.float64).view(np.uint64),
                np.asarray(list(expected_actions.values()), dtype=np.float64).view(np.uint64))
            self.assertEqual(list(result.Q[state]), agent.legal_actions_cache[state])
        np.testing.assert_array_equal(
            np.asarray(result.reward_iteration, dtype=np.float64).view(np.uint64),
            np.asarray(expected_rewards, dtype=np.float64).view(np.uint64))
        self.assertEqual(result.steps_per_episode, source_steps)
        self.assertEqual(result.total_steps, sum(source_steps))
        self.assert_numpy_state_equal(numpy_after_source, np.random.get_state())
        self.assertEqual(random.getstate(), python_before)
        return result

    def test_reachable_obstacle_map_matches_source_beyond_nominal_100_steps(self):
        result = self.compare()
        # Released source leaves t=1 unchanged. This catches a silent 100-step
        # repair, and verifies the exact completed episode beyond that limit.
        self.assertGreater(max(result.steps_per_episode), 100)

    def test_greedy_ties_keep_nondefault_action_insertion_order(self):
        self.compare(seed=211, actions=(3, 1, 2, 0), epsilon=0.)

    def test_exploration_and_default_update_parameters_match_source(self):
        self.compare(seed=126, epsilon=1., alpha=.1, gamma=.9, episodes=10)

    def test_one_cell_start_at_goal_has_empty_q_and_no_training_draws(self):
        result = self.compare(episodes=7, shape=(1, 1), obstacles=(),
                              start=(0, 0), goal=(0, 0))
        self.assertEqual(result.Q, {})
        self.assertEqual(result.reward_iteration, [0.] * 7)
        self.assertEqual(result.steps_per_episode, [0] * 7)
        self.assertEqual(result.choice_uint32_draws, 0)

    def test_four_thousand_episodes_preserve_complete_source_training(self):
        # A small reachable map keeps the publication episode count practical
        # in a unit test without reducing training or imposing a step budget.
        result = self.compare(seed=37, episodes=4000, shape=(2, 3),
                              obstacles=((1, 0),), start=(0, 0), goal=(2, 1))
        self.assertEqual(len(result.reward_iteration), 4000)
        self.assertGreater(result.total_steps, 4000)


if __name__ == '__main__':
    unittest.main()
