"""Native DP preparation stays outside benchmark planning timers."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from comparison_workflow import core, engine
from risk_aware_dp import _sparse


class SelectionReached(Exception):
    pass


class DpPreparationTests(unittest.TestCase):
    def test_unavailable_optional_backend_keeps_dense_planning_available(self):
        problem = core.Problem((2, 3), frozenset(), (0, 0), (2, 0),
            ((1, 1),), ((1, 1),), horizon=4, scenarios=2, episodes=1)
        forecasts = np.zeros((2, 1, 5, 2), dtype=np.int32)
        with patch.object(_sparse, 'load_kernel', return_value=None) as load:
            self.assertIsNone(core.prepare_default_planner())
            result = core.call_planner(core.default_planner, problem, forecasts, 7)
        self.assertTrue(load.called)
        self.assertEqual(result['status'], 'planned')
        self.assertEqual(result['path'][-1], problem.goal)

    def test_worker_preparation_only_prepares_builtin_dp(self):
        with patch.object(engine, 'prepare_default_planner') as prepare, \
                patch('comparison_workflow._support.forecast_literal.load_kernel'), \
                patch('comparison_workflow._support.q_learning_literal.load_q_kernel'):
            engine._prepare_kernels({'algorithm': 'dp', 'mdp_backend': 'python'})
            prepare.assert_called_once_with()
            prepare.reset_mock()
            engine._prepare_kernels({'algorithm': 'custom:plan', 'mdp_backend': 'python'})
            prepare.assert_not_called()

    def run_until_selection(self, *, algorithm, cached):
        """Exercise both trial branches without external sources or native builds."""
        events = []
        forecasts = np.zeros((2, 2, 9, 2), dtype=np.int32)

        class Learner:
            pass

        class Simulator:
            def simulate(self):
                base.CONTEXT['phases']['forecasting_with_state_propagation'] = 0.

        class Generator:
            pass

        class RecordingClock(engine.PlanningClock):
            def time(self):
                events.append('planning clock')
                return super().time()

        def evaluate(_):
            base.SOURCE['MPRLQLearningAgent']()
            simulator = base.SOURCE['MultiHumanSimulator']()
            base.SOURCE['time'].time()
            simulator.simulate()
            base.SOURCE['time'].time()
            base.SOURCE['Evaluation_collision_with_human'](
                [(0, 0), (1, 0), (2, 0), (3, 0)], simulator, (3, 0))

        source = {'MPRLQLearningAgent': Learner, 'MultiHumanSimulator': Simulator,
            'MultiPathGenerator': Generator, 'evaluation_mprl': evaluate}
        batch = SimpleNamespace(coordinates=lambda: forecasts.transpose(0, 2, 1, 3))
        base = SimpleNamespace(initialize=Mock(), SOURCE=source,
            ACCEL=SimpleNamespace(latest_forecast=SimpleNamespace(batch=batch)))
        cache = Mock()
        cache.exists.return_value = cached
        cache.load_inputs.return_value = (forecasts, {}, {})

        def select(*args):
            events.append('selection')
            raise SelectionReached

        config = {'algorithm': algorithm, 'smoke': True, 'scenarios': 2,
            'episodes': 1, 'candidates': 2, 'mprl_variant': 'repaired'}
        with patch.object(engine, 'dependencies', return_value=(base, None, None)), \
                patch.object(engine, 'load_planner', return_value=lambda *args: None), \
                patch.object(engine, '_trial_cache', return_value=cache), \
                patch.object(engine, 'prepare_default_planner',
                    side_effect=lambda: events.append('prepare')) as prepare, \
                patch.object(engine, 'call_planner', side_effect=select), \
                patch.object(engine, 'PlanningClock', RecordingClock), \
                patch('comparison_workflow.reference.load_definitions',
                    return_value={'Evaluation_collision_with_human': None}), \
                patch('comparison_workflow._support.forecast_literal.load_kernel'), \
                patch('comparison_workflow._support.q_learning_literal.load_q_kernel'):
            with self.assertRaises(SelectionReached):
                engine.run_trial(2, 7, config, Path('/unused-output'))
            self.assertEqual(prepare.call_count, int(algorithm == 'dp'))
        return events

    def test_direct_trials_prepare_dp_before_timing_in_both_cache_branches(self):
        for cached in (False, True):
            with self.subTest(cached=cached):
                events = self.run_until_selection(algorithm='dp', cached=cached)
                self.assertEqual(events[0], 'prepare')
                self.assertEqual(events[-1], 'selection')
                self.assertEqual(events.count('planning clock'), 0 if cached else 2)

    def test_direct_custom_trials_skip_dp_preparation(self):
        for cached in (False, True):
            with self.subTest(cached=cached):
                events = self.run_until_selection(algorithm='custom:plan', cached=cached)
                self.assertNotIn('prepare', events)
                self.assertEqual(events[-1], 'selection')


if __name__ == '__main__':
    unittest.main()
