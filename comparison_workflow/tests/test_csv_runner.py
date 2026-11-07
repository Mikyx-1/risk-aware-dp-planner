"""Comparison artifacts retain scores/settings and clean up working files."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from comparison_workflow.csv_runner import run_csv_study
from comparison_workflow.engine import METHODS


def result_row(k, seed):
    scoring = {'conflicts': 0, 'success': 1, 'reached_goal': True, 'reward': 2.}
    result = {'status': 'planned', 'path_steps': 3, 'planned_steps': 3,
              'physical': dict(scoring), 'source': dict(scoring),
              'planning_wall_seconds': .2, 'planning_cpu_seconds': .18}
    return {'humans': k, 'seed': seed, 'shortest_path_steps': 3,
            'results': {method: dict(result) for method in METHODS}}


class CsvRunnerTests(unittest.TestCase):
    def setUp(self):
        self.config = {'algorithm': 'dp', 'humans': [2], 'rounds': 1, 'workers': 1,
                       'scenarios': 16, 'episodes': 30, 'candidates': 16,
                       'horizon': 8, 'seed': 41, 'smoke': True}
        self.available = {method: {'available': True} for method in METHODS[:-1]}

    def test_measurements_summary_and_settings_persist_without_working_files(self):
        working_paths = []

        def runner(k, seed, config, working):
            working_paths.append(Path(working))
            (Path(working)/'tapes'/'test_tape.npz').write_bytes(b'fixture')
            return result_row(k, seed)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'new'/'results.csv'
            result = run_csv_study(self.config, output, trial_runner=runner,
                                   availability=self.available)
            self.assertTrue(result['complete'])
            self.assertEqual(result['csv'], str(output.resolve()))
            self.assertEqual(sorted(path.relative_to(folder).as_posix()
                              for path in Path(folder).rglob('*') if path.is_file()),
                             ['new/results.csv', 'new/results_metric.json', 'new/results_overall.csv'])
            with output.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(row['status'] == 'complete' for row in rows))
            self.assertTrue(all(row['overall_score_status'] == 'synthetic_smoke' for row in rows))
            with Path(result['overall_csv']).open(newline='') as stream:
                summaries = list(csv.DictReader(stream))
            self.assertEqual(len(summaries), 5)
            self.assertTrue(all(float(row['overall_score']) > 0 for row in summaries))
            metric = json.loads(Path(result['metric_json']).read_text())
            self.assertEqual(metric['planning_budget_seconds'], .1)
            self.assertEqual(metric['weights'], dict(safe_success=.50, completion=.15,
                collision_avoidance=.25, path_efficiency=.09, planning_efficiency=.01))
            self.assertEqual(metric['aggregation'], 'equal_configuration_mean')
            self.assertTrue(working_paths)
            self.assertTrue(all(not path.exists() and not path.parent.exists()
                                for path in working_paths))

    def test_existing_output_is_rejected_before_any_planning(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'results.csv'
            output.write_text('existing measurements')
            with patch('comparison_workflow.csv_runner.run_study') as study:
                with self.assertRaises(FileExistsError):
                    run_csv_study(self.config, output)
                study.assert_not_called()
            self.assertEqual(output.read_text(), 'existing measurements')
            self.assertEqual(list(Path(folder).iterdir()), [output])

    def test_existing_companion_is_rejected_before_planning(self):
        for suffix in ('_overall.csv', '_metric.json'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as folder:
                output = Path(folder)/'results.csv'
                companion = Path(folder)/('results' + suffix)
                companion.write_text('previous result')
                with patch('comparison_workflow.csv_runner.run_study') as study:
                    with self.assertRaises(FileExistsError):
                        run_csv_study(self.config, output)
                    study.assert_not_called()
                self.assertFalse(output.exists())
                self.assertEqual(companion.read_text(), 'previous result')

    def test_invalid_metric_settings_are_rejected_before_planning(self):
        with tempfile.TemporaryDirectory() as folder:
            for updates in ({'planning_budget_seconds': 0}, {'score_weights': {'safe_success': 1}}):
                with self.subTest(updates=updates):
                    with patch('comparison_workflow.csv_runner.run_study') as study:
                        with self.assertRaises(ValueError):
                            run_csv_study(dict(self.config, **updates), Path(folder)/'bad.csv')
                        study.assert_not_called()
                    self.assertEqual(list(Path(folder).iterdir()), [])

    def test_directory_output_is_rejected_before_any_planning(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('comparison_workflow.csv_runner.run_study') as study:
                with self.assertRaisesRegex(ValueError, '.csv'):
                    run_csv_study(self.config, Path(folder)/'run_directory')
                study.assert_not_called()
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_partial_measurements_are_explicitly_incomplete_and_working_files_removed(self):
        config = dict(self.config, rounds=2)
        working_paths = []

        def runner(k, seed, settings, working):
            working_paths.append(Path(working))
            if seed == settings['seed'] + 1:
                raise RuntimeError('Synthetic second-trial failure')
            return result_row(k, seed)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'partial.csv'
            with self.assertRaisesRegex(RuntimeError, 'second-trial failure') as caught:
                run_csv_study(config, output, trial_runner=runner,
                              availability=self.available)
            with output.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(row['status'] == 'incomplete' for row in rows))
            self.assertTrue(all(row['study_status'] == 'incomplete' for row in rows))
            self.assertTrue(all(row['requested_trials'] == '2'
                                and row['completed_trials'] == '1' for row in rows))
            self.assertTrue(all(not path.exists() and not path.parent.exists()
                                for path in working_paths))
            self.assertEqual(list(Path(folder).iterdir()), [output])
            self.assertTrue(any(str(output) in note
                                for note in getattr(caught.exception, '__notes__', [])))

    def test_failure_before_any_measurement_does_not_create_a_result(self):
        working_paths = []

        def runner(k, seed, config, working):
            working_paths.append(Path(working))
            raise RuntimeError('Synthetic first-trial failure')

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'empty.csv'
            with self.assertRaisesRegex(RuntimeError, 'first-trial failure'):
                run_csv_study(self.config, output, trial_runner=runner,
                              availability=self.available)
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(folder).iterdir()), [])
            self.assertTrue(all(not path.exists() and not path.parent.exists()
                                for path in working_paths))


if __name__ == '__main__':
    unittest.main()
