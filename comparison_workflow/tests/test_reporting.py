"""Meaningful failure-denominator and incomplete-run reporting checks."""
import copy
import csv
from pathlib import Path
import tempfile
import unittest

from comparison_workflow.reporting import METHODS, write_reports


def outcome(*, goal=True, contacts=0, status='planned'):
    scoring = {'conflicts': contacts, 'success': int(goal and contacts == 0),
               'reached_goal': goal, 'reward': 0.}
    return {'status': status, 'path_steps': 2 if goal else 0,
        'planned_steps': 2 if goal else 0, 'physical': dict(scoring), 'source': dict(scoring),
        'planning_wall_seconds': .01, 'planning_cpu_seconds': .009}


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {'coverage_complete': True,
            'config': {'workers': 1, 'rounds': 2, 'humans': [2]}}
        self.rows = [{'humans': 2, 'seed': seed,
            'results': {method: outcome(contacts=1) for method in METHODS}}
            for seed in (11, 12)]

    def test_no_path_remains_failure_and_completed_only_metric_is_separate(self):
        self.rows[0]['results']['candidate'] = outcome(goal=False, status='no_path')
        with tempfile.TemporaryDirectory() as folder:
            summary = write_reports(Path(folder), self.rows, self.manifest)
            self.assertTrue(summary['complete'])
            metric = summary['counts']['2']['methods']['candidate']['physical']
            self.assertEqual(metric['trials'], 2)
            self.assertEqual(metric['collision_free_goal_success'], 0.)
            self.assertEqual(metric['goal_completion_rate'], .5)
            self.assertEqual(metric['mean_conflicts_all_trials'], .5)
            self.assertEqual(metric['mean_conflicts_goal_completed_only'], 1.)
            self.assertEqual(metric['failure_counts']['no_path'], 1)
            paired = summary['counts']['2']['paired_physical']['astar']
            self.assertEqual(paired['candidate_minus_baseline_goal_completion']['mean'], -.5)
            with (Path(folder)/'results.csv').open() as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(len(records), 10)
            self.assertTrue((Path(folder)/'report.md').is_file())

    def test_missing_method_and_duplicate_pairs_cannot_claim_complete(self):
        self.rows[1]['seed'] = self.rows[0]['seed']
        del self.rows[0]['results']['rrt']
        with tempfile.TemporaryDirectory() as folder:
            summary = write_reports(Path(folder), self.rows, self.manifest)
        self.assertFalse(summary['complete'])
        self.assertTrue(any('Duplicate' in issue for issue in summary['issues']))
        self.assertTrue(any('missing rrt' in issue for issue in summary['issues']))

    def test_parallel_timing_is_not_presented_as_a_sequential_benchmark(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['config']['workers'] = 2
        with tempfile.TemporaryDirectory() as folder:
            summary = write_reports(Path(folder), self.rows, manifest)
            text = (Path(folder)/'report.md').read_text()
        self.assertTrue(summary['timing_is_parallel_diagnostic'])
        self.assertIn('diagnostic only', text)

    def test_unverified_coverage_cannot_claim_complete(self):
        manifest = dict(self.manifest, coverage_complete=False)
        with tempfile.TemporaryDirectory() as folder:
            summary = write_reports(Path(folder), self.rows, manifest)
        self.assertFalse(summary['complete'])

    def test_nonfinite_timing_is_rejected(self):
        self.rows[0]['results']['candidate']['planning_wall_seconds'] = float('nan')
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'planning wall'):
                write_reports(Path(folder), self.rows, self.manifest)

    def test_smoke_is_prominently_not_performance_evidence(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['config']['smoke'] = True
        with tempfile.TemporaryDirectory() as folder:
            summary = write_reports(Path(folder), self.rows, manifest)
            text = (Path(folder)/'report.md').read_text()
        self.assertTrue(summary['complete'])
        self.assertTrue(summary['smoke_only'])
        self.assertFalse(summary['performance_evidence'])
        self.assertIn('Synthetic wiring smoke—not paper performance evidence.', text)

    def test_cache_hit_costs_are_not_fresh_baseline_timings(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['config']['baseline_cache'] = '/tmp/example-cache'
        self.rows[0]['cache_hit'] = True
        with tempfile.TemporaryDirectory() as folder:
            summary = write_reports(Path(folder), self.rows, manifest)
            text = (Path(folder)/'report.md').read_text()
        self.assertTrue(summary['baseline_timings_cached'])
        self.assertIn('not fresh timing measurements', text)
        self.assertIn('--no-cache', text)


if __name__ == '__main__':
    unittest.main()
