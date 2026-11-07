"""CLI scoring settings are validated before source setup or planner execution."""
import contextlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch


class ScoreCliTests(unittest.TestCase):
    @staticmethod
    def command():
        path = Path(__file__).resolve().parents[2] / 'compare.py'
        spec = importlib.util.spec_from_file_location('_score_cli_test', path)
        command = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(command)
        return command

    def run_command(self, arguments):
        result = dict(csv='result.csv', overall_csv='result_overall.csv',
                      metric_json='result_metric.json')
        with patch('sys.argv', ['compare.py', '--offline', *arguments]), \
             patch('comparison_workflow.csv_runner.run_csv_study', return_value=result) as run, \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            code = self.command().main()
        self.assertEqual(code, 0)
        return run.call_args.args[0]

    def test_defaults_pass_quality_weights_and_100_ms_budget(self):
        config = self.run_command([])
        self.assertEqual(config['score_weights'], dict(safe_success=.50, completion=.15,
            collision_avoidance=.25, path_efficiency=.09, planning_efficiency=.01))
        self.assertEqual(config['planning_budget_seconds'], .1)

    def test_custom_weights_follow_documented_criterion_order(self):
        config = self.run_command(['--score-weights', '0.4,0.1,0.2,0.15,0.15',
                                   '--planning-budget-seconds', '0.05'])
        self.assertEqual(config['score_weights'], dict(safe_success=.4, completion=.1,
            collision_avoidance=.2, path_efficiency=.15, planning_efficiency=.15))
        self.assertEqual(config['planning_budget_seconds'], .05)
        equal_weights = self.run_command(['--score-weights', '0.2,0.2,0.2,0.2,0.2'])
        self.assertEqual(equal_weights['score_weights'], dict.fromkeys(config['score_weights'], .2))

    def test_invalid_profiles_do_not_start_the_study(self):
        cases = [['--score-weights', '0.5,0.5'],
                 ['--score-weights', '0.1,0.1,0.1,0.1,0.1'],
                 ['--score-weights', 'nan,0.2,0.2,0.2,0.2'],
                 ['--planning-budget-seconds', '0']]
        for arguments in cases:
            with self.subTest(arguments=arguments), \
                 patch('sys.argv', ['compare.py', '--offline', *arguments]), \
                 patch('comparison_workflow.csv_runner.run_csv_study') as run, \
                 patch('comparison_workflow.sources.fetch_sources') as fetch, \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.command().main()
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()
                fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
