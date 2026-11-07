"""Native MDP must preserve complete source training and continuation state."""
import copy
import random
import unittest

import numpy as np

from comparison_workflow.mdp_native import prepare, train_mdp
from comparison_workflow.paper_baselines import _definitions, _namespace, _source


def definitions():
    namespace = _namespace()
    for role,names in [('environment',{'Env'}),
                       ('humans',{'Agent','HumanAgent','MultiHumanSimulator'}),
                       ('mdp',None)]:
        _definitions(_source(role)[0],namespace,names)
    return namespace


class NativeMdpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = definitions()
        prepare()

    def setUp(self):
        self.python_state,self.numpy_state = random.getstate(),np.random.get_state()

    def tearDown(self):
        random.setstate(self.python_state)
        np.random.set_state(self.numpy_state)

    def assert_numpy_state(self, expected):
        actual = np.random.get_state()
        self.assertEqual(expected[0],actual[0])
        np.testing.assert_array_equal(expected[1],actual[1])
        self.assertEqual(expected[2:],actual[2:])

    def parity(self, *, seed, episodes=25, epsilon=.7, alpha=.7, gamma=.9,
               width=5, height=4, obstacles=((2,1),),
               start=(0,0),goal=(4,3), human_starts=((4,0),(0,3)),
               human_goals=((0,3),(4,0)), warm=False, factor=.1):
        random.seed(seed); np.random.seed(seed)
        random.gauss(0,1); np.random.normal()  # Nonempty Gaussian caches.
        env = self.source['Env'](start,goal,set(obstacles),(height,width))
        agent = self.source['QLearningAgent'](env,list(range(4)),episodes)
        humans = self.source['MultiHumanSimulator'](env,list(human_starts),list(human_goals),len(human_starts))
        for h in humans.agents:
            h.factor = factor
        if warm:
            for _ in range(3):
                humans._simulate_step()
        native_agent,native_humans = copy.deepcopy((agent,humans))
        old_paths = {h.agent_id:h.path for h in native_humans.agents}
        old_cache_values = {h.agent_id:{key:value for key,value in h.neighbors_cache.items()}
                            for h in native_humans.agents}
        before_py,before_np = random.getstate(),np.random.get_state()
        expected_q,expected_rewards = agent.q_learning_with_human(alpha,gamma,epsilon,start,goal,humans)
        after_py,after_np = random.getstate(),np.random.get_state()
        # Route generation remains the unmodified author implementation.
        expected_route = self.source['path_generator_with_human'](env,expected_q,start,goal,2*(width+height))
        route_py,route_np = random.getstate(),np.random.get_state()
        random.setstate(before_py);np.random.set_state(before_np)
        q,rewards = train_mdp(native_agent,native_humans,alpha,gamma,epsilon,start,goal)
        self.assertEqual(list(expected_q),list(q))
        for point in expected_q:
            self.assertEqual(list(expected_q[point]),list(q[point]))
            self.assertEqual(expected_q[point],q[point])
        self.assertEqual(expected_rewards,rewards)
        self.assertEqual(after_py,random.getstate())
        self.assert_numpy_state(after_np)
        self.assertEqual([h.agent_id for h in humans.agents],
                         [h.agent_id for h in native_humans.agents])
        indexed_native = {h.agent_id:h for h in native_humans.agents}
        for expected in humans.agents:
            actual = indexed_native[expected.agent_id]
            self.assertEqual({key:value for key,value in vars(expected).items() if key!='env'},
                             {key:value for key,value in vars(actual).items() if key!='env'})
            self.assertEqual(list(expected.neighbors_cache),list(actual.neighbors_cache))
        self.assertEqual(humans.conflict_count,native_humans.conflict_count)
        for human in native_humans.agents:
            original_path,old_values = old_paths[human.agent_id],old_cache_values[human.agent_id]
            if episodes:
                self.assertIsNot(original_path,human.path)
            for key,value in old_values.items():
                self.assertIs(value,human.neighbors_cache[key])
        route = self.source['path_generator_with_human'](native_agent.env,q,start,goal,2*(width+height))
        self.assertEqual(expected_route,route)
        self.assertEqual(route_py,random.getstate())
        self.assert_numpy_state(route_np)

    def test_exact_training_live_state_and_route_for_multiple_stochastic_seeds(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                self.parity(seed=seed)

    def test_exact_greedy_and_exploration_ties_at_parameter_boundaries(self):
        for epsilon in (0.,1.):
            for alpha,gamma in ((1.,0.),(.1,.9)):
                with self.subTest(epsilon=epsilon,alpha=alpha,gamma=gamma):
                    # A fixed human at the robot's initial cell leaves a
                    # collision-free reachable component. A zero-discount,
                    # greedy source learner can otherwise cycle forever when
                    # a permanent human penalty separates it from the goal.
                    self.parity(seed=17,epsilon=epsilon,alpha=alpha,gamma=gamma,
                                human_starts=((0,0),),human_goals=((0,0),))

    def test_initial_priority_back_memory_caches_and_aliases_are_retained(self):
        self.parity(seed=29,warm=True,episodes=30)

    def test_goal_priority_waiting_and_probability_boundaries(self):
        for factor in (0.,.25):
            with self.subTest(factor=factor):
                self.parity(seed=44,factor=factor,human_starts=((4,2),(0,2)),
                            human_goals=((4,3),(0,3)))

    def test_settled_overlapping_humans_retain_conflicts_priority_and_rng(self):
        # All agents wait at their goals for every learning step. Two share
        # a goal so the source still records conflicts on every step.
        self.parity(seed=93,episodes=40,
                    human_starts=((4,1),(4,1),(0,0)),
                    human_goals=((4,1),(4,1),(0,0)))

    def test_robot_already_at_goal_matches_resets_without_random_draws(self):
        self.parity(seed=81,start=(4,3),goal=(4,3),warm=True)

    def test_prepare_does_not_consume_either_random_stream(self):
        before = random.getstate(),np.random.get_state()
        prepare()
        self.assertEqual(before[0],random.getstate())
        self.assert_numpy_state(before[1])

    def test_noncanonical_actions_or_rewards_are_rejected_before_rng_draws(self):
        env = self.source['Env']((0,0),(2,1),set(),(2,3))
        humans = self.source['MultiHumanSimulator'](env,[(2,0)],[(0,1)],1)
        agent = self.source['QLearningAgent'](env,[3,2,1,0],1)
        before = random.getstate(),np.random.get_state()
        with self.assertRaisesRegex(ValueError,'canonical'):
            train_mdp(agent,humans,.7,.9,.7,(0,0),(2,1))
        self.assertEqual(before[0],random.getstate())
        self.assert_numpy_state(before[1])


if __name__=='__main__':
    unittest.main()
