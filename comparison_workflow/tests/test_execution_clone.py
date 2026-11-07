"""Fast execution clones preserve source state and isolate mutable containers."""
import copy
from types import SimpleNamespace
import random
import unittest

import numpy as np

from comparison_workflow.core import isolated_rng
from comparison_workflow.engine import _clone_execution_simulator
from comparison_workflow.reference import load_definitions
from comparison_workflow._support.execution_tapes import capture_tape


class ExecutionCloneTests(unittest.TestCase):
    def test_source_execution_and_rng_match_deepcopy_without_mutating_inputs(self):
        try:
            source = load_definitions()
        except FileNotFoundError:
            self.skipTest('Pinned author sources unavailable')
        env = source['Env']((0, 0), (4, 0), set(), (5, 5))
        simulator = source['MultiHumanSimulator'](
            env, [(4, 1), (0, 3)], [(0, 1), (4, 3)], 2, steps_per_sim=20)
        for agent in simulator.agents:
            for point in env.able_state:
                agent.neighbors_cache[point] = env.get_legal_neighbors_human(point)
            agent.back_point = (2, 2)
        simulator.agents.reverse()
        before = copy.deepcopy(simulator)
        with isolated_rng(123):
            expected = capture_tape(simulator, 20)
            expected_rng = random.getstate()
        with isolated_rng(123):
            actual = capture_tape(simulator, 20,
                                  clone_simulator=_clone_execution_simulator)
            self.assertEqual(random.getstate(), expected_rng)
        np.testing.assert_array_equal(actual.positions_by_id, expected.positions_by_id)
        np.testing.assert_array_equal(actual.order, expected.order)
        self.assertEqual(actual.human_ids, expected.human_ids)
        self.assertEqual(simulator.conflict_count, before.conflict_count)
        for agent, original in zip(simulator.agents, before.agents):
            for field in ('path', 'state', 'back_point', 'neighbors_cache', 'num_neighbors'):
                self.assertEqual(getattr(agent, field), getattr(original, field))
        clone = _clone_execution_simulator(simulator)
        clone.agents[0].path.append((2, 2))
        point = next(iter(clone.agents[0].neighbors_cache))
        clone.agents[0].neighbors_cache[point].clear()
        self.assertEqual(simulator.agents[0].path, before.agents[0].path)
        self.assertEqual(simulator.agents[0].neighbors_cache,
                         before.agents[0].neighbors_cache)

    def test_unknown_layout_keeps_deepcopy_behavior(self):
        original = SimpleNamespace(values=[[1]])
        clone = _clone_execution_simulator(original)
        clone.values[0].append(2)
        self.assertEqual(original.values, [[1]])
