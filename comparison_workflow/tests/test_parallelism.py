"""Automatic throughput mode stays bounded and explicit timing runs stay serial."""
import unittest
from unittest.mock import patch

from comparison_workflow.parallelism import worker_count


class WorkerCountTests(unittest.TestCase):
    def test_auto_respects_affinity_and_caps_processes_and_trials(self):
        with patch('os.sched_getaffinity', return_value=set(range(32)), create=True):
            self.assertEqual(worker_count('auto', 1800), 12)
            self.assertEqual(worker_count('auto', 3), 3)
        with patch('os.sched_getaffinity', return_value={2, 4}, create=True):
            self.assertEqual(worker_count('auto', 1800), 2)

    def test_portable_cpu_count_fallback(self):
        with patch('os.sched_getaffinity', side_effect=OSError, create=True), \
                patch('os.cpu_count', return_value=None):
            self.assertEqual(worker_count('auto', 1800), 1)

    def test_explicit_sequential_and_larger_counts(self):
        self.assertEqual(worker_count('1', 1800), 1)
        self.assertEqual(worker_count('12', 1800), 12)
        self.assertEqual(worker_count('12', 2), 2)

    def test_invalid_values_rejected(self):
        for value in ('0', '-1', 'many', '1.5', 'Auto', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                worker_count(value, 1800)
