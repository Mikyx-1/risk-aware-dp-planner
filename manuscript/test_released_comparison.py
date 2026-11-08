"""Regression checks for shared-world replay and unrepaired failure handling."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from released_comparison import ORIGINAL, read_rows, replay_trial
from comparison_workflow.configurations import resolve_configuration
from comparison_workflow.reference import load_definitions
from comparison_workflow._support.accelerated_source import AcceleratedSource
from comparison_workflow._support.forecast_literal import load_kernel
from comparison_workflow._support.q_learning_literal import load_q_kernel


class EmptyGenerator:
    def __init__(self, *args, **kwargs):
        pass

    def generate_paths(self):
        return {}


class BrokenGenerator(EmptyGenerator):
    def generate_paths(self):
        raise KeyError('untrained source state')


@unittest.skipUnless(ORIGINAL.is_file(),
    'Optional replay checks require the local manuscript/data study records')
class ReleasedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = read_rows(ORIGINAL)[0]
        cls.problem = resolve_configuration(cls.original['configuration_id'],
            {'scenarios': 2000, 'episodes': 4000})
        cls.namespace = load_definitions()
        cls.accelerator = AcceleratedSource(cls.namespace)
        load_kernel()
        load_q_kernel()

    def replay(self, original=None):
        return replay_trial(self.original if original is None else original,
                            self.problem, self.namespace, self.accelerator)

    def test_unmodified_source_replays_identical_world(self):
        result = self.replay()
        self.assertEqual(result['forecast_sha256'], self.original['forecast_sha256'])
        self.assertEqual(result['tape_sha256'], self.original['tape_sha256'])
        self.assertTrue(result['original_outcomes_verified'])
        self.assertEqual(result['result']['status'], 'planned')
        self.assertIsNone(result['failure'])

    def test_empty_pool_is_failure_without_fallback(self):
        with patch.dict(self.namespace, MultiPathGenerator=EmptyGenerator):
            result = self.replay()
        self.assertEqual(result['path'], [self.problem.start])
        self.assertEqual(result['result']['status'], 'no_path')
        self.assertEqual(result['result']['physical']['success'], 0)
        self.assertFalse(result['result']['physical']['reached_goal'])
        self.assertEqual(result['filtered_candidates'], 0)

    def test_source_exception_is_recorded_without_partial_pool_or_rescue(self):
        with patch.dict(self.namespace, MultiPathGenerator=BrokenGenerator):
            result = self.replay()
        self.assertEqual(result['failure']['type'], 'KeyError')
        self.assertEqual(result['result']['status'], 'no_path')
        self.assertEqual(result['path'], [self.problem.start])
        self.assertEqual(result['result']['physical']['success'], 0)
        self.assertTrue(result['original_outcomes_verified'])

    def test_changed_forecast_is_rejected_before_execution_scoring(self):
        changed = {**self.original, 'forecast_sha256': '0'*64}
        with self.assertRaisesRegex(AssertionError, 'Frozen forecast differs'):
            self.replay(changed)


if __name__ == '__main__':
    unittest.main()
