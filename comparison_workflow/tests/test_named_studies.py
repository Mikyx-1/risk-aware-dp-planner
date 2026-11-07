"""Repeated K=1 scenarios must retain separate geometry, deadlines and identity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from comparison_workflow.configurations import (
    PAPER_CONFIGURATIONS, TABLE4_CONFIGURATIONS, configuration_source,
)
from comparison_workflow.engine import METHODS, make_problem, run_study


def fake_trial(k, seed, config, output):
    contacts = config['configurations'].index(config['configuration_id'])
    score = {'conflicts': contacts, 'success': int(contacts == 0),
             'reached_goal': True, 'reward': 1.0}
    result = {'status': 'planned', 'planned_steps': 2, 'path_steps': 2,
              'reached_goal': True, 'source': dict(score), 'physical': dict(score),
              'planning_wall_seconds': .01, 'planning_cpu_seconds': .009}
    return {'humans': k, 'seed': seed,
            'results': {name: copy.deepcopy(result) for name in METHODS}}


class NamedStudyTests(unittest.TestCase):
    def setUp(self):
        if self._testMethodName == 'test_invalid_override_fails_before_output_creation':
            return
        for name in TABLE4_CONFIGURATIONS:
            try:
                configuration_source(name)
            except FileNotFoundError:
                self.skipTest('Fetch pinned maps before named-study integration checks')

    @staticmethod
    def config(**changes):
        result = {'algorithm': 'dp', 'configurations': list(TABLE4_CONFIGURATIONS),
                  'rounds': 1, 'workers': 1, 'scenarios': 2, 'episodes': 1,
                  'candidates': 2, 'seed': 500, 'horizon': 80}
        result.update(changes)
        return result

    @staticmethod
    def availability():
        return {name: {'available': True} for name in METHODS if name != 'candidate'}

    def run_named(self, config, output, trial=fake_trial):
        return run_study(config, output, trial_runner=trial, availability=self.availability())

    def test_three_k1_maps_keep_separate_jobs_metrics_and_map_provenance(self):
        scheduled = []

        def trial(k, seed, config, output):
            problem = make_problem(k, config)
            scheduled.append((config['configuration_id'], seed, problem.shape, problem.horizon))
            return fake_trial(k, seed, config, output)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'study'
            summary = self.run_named(self.config(), output, trial)
            manifest = json.loads((output / 'manifest.json').read_text())
            rows = [json.loads(line) for line in (output / 'trials.jsonl').read_text().splitlines()]
        self.assertTrue(summary['complete'])
        self.assertEqual(scheduled, [
            ('table4_10x10_k1', 500, (10, 10), 20),
            ('table4_20x20_k1', 501, (20, 20), 40),
            ('table4_40x40_k1', 502, (40, 40), 80),
        ])
        self.assertEqual(set(summary['counts']), set(TABLE4_CONFIGURATIONS))
        for index, name in enumerate(TABLE4_CONFIGURATIONS):
            self.assertEqual(summary['counts'][name]['methods']['candidate']['physical']
                             ['mean_conflicts_all_trials'], index)
            source = configuration_source(name)
            self.assertEqual(manifest['configuration_sources'][name], source)
            self.assertEqual(manifest['source_sha256'][source['local_path']], source['sha256'])
        self.assertEqual([row['configuration']['horizon'] for row in rows], [20, 40, 80])
        self.assertEqual(summary['missing_paper_methods'], ['dqn'])
        self.assertFalse(summary['full_paper_reproduction_complete'])

    def test_all_eight_published_configurations_are_scheduled(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_named(self.config(configurations=list(PAPER_CONFIGURATIONS)),
                                    Path(temporary) / 'study')
        self.assertTrue(result['complete'])
        self.assertEqual(result['trials'], 8)
        self.assertEqual(result['missing_paper_configurations'], [])
        self.assertFalse(result['paper_method_coverage_complete'])

    def test_unexpected_configuration_or_human_count_cannot_claim_completion(self):
        for mutation in ('configuration', 'humans'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'study'

                def trial(k, seed, config, folder):
                    row = fake_trial(k, seed, config, folder)
                    if mutation == 'configuration':
                        row['configuration_id'] = 'table5_40x40_k2'
                    else:
                        row['humans'] = 2
                    return row

                with self.assertRaises(ValueError):
                    self.run_named(self.config(), output, trial)
                manifest = json.loads((output / 'manifest.json').read_text())
                self.assertEqual(manifest['status'], 'failed')
                self.assertFalse(json.loads((output / 'summary.json').read_text())['complete'])

    def test_horizon_override_is_recorded_as_the_actual_problem(self):
        def trial(k, seed, config, output):
            self.assertEqual(make_problem(k, config).horizon, 22)
            return fake_trial(k, seed, config, output)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'study'
            self.run_named(self.config(configurations=['table4_10x10_k1'], horizon_override=22),
                           output, trial)
            manifest = json.loads((output / 'manifest.json').read_text())
            row = json.loads((output / 'trials.jsonl').read_text())
        self.assertEqual(manifest['configurations'][0]['horizon'], 22)
        self.assertFalse(manifest['configurations'][0]['paper_configuration'])
        self.assertEqual(row['configuration']['horizon'], 22)

    def test_invalid_override_fails_before_output_creation(self):
        for horizon in (0, -1, True, 20.5):
            with self.subTest(horizon=horizon), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'study'
                with self.assertRaisesRegex(ValueError, 'positive integer'):
                    self.run_named(self.config(horizon_override=horizon), output)
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
