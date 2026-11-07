"""Map/K grids must reach the command line and retain their human layouts."""
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from comparison_workflow.configurations import (
    configuration_source, resolve_configuration, select_configurations,
)
from comparison_workflow.csv_runner import run_csv_study
from comparison_workflow.engine import METHODS, make_problem


ROOT = Path(__file__).resolve().parents[2]


def fake_trial(k, seed, config, output):
    """Exercise scheduling and reporting, with no training or forecasting."""
    problem = make_problem(k, config)
    contacts = config['configurations'].index(config['configuration_id'])
    score = {'conflicts': contacts, 'success': int(contacts == 0),
             'reached_goal': True, 'reward': 1.0}
    value = {'status': 'planned', 'planned_steps': 2, 'path_steps': 2,
             'reached_goal': True, 'physical': dict(score), 'source': dict(score),
             'planning_wall_seconds': .01, 'planning_cpu_seconds': .009}
    return {'humans': k, 'seed': seed,
            'actual_forecast_shape': [config['scenarios'], k, problem.horizon + 1, 2],
            'results': {method: copy.deepcopy(value) for method in METHODS}}


class GridCliTests(unittest.TestCase):
    def cli(self, *arguments):
        return subprocess.run([sys.executable, str(ROOT/'compare.py'), *arguments],
                              cwd=ROOT, capture_output=True, text=True, timeout=30)

    def listed(self, *arguments):
        completed = self.cli(*arguments, '--list-configs')
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        return json.loads(completed.stdout)

    def test_default_cli_selects_all_eighteen_map_human_combinations(self):
        listed = self.listed()
        self.assertEqual(listed['suite'], 'grid')
        configurations = listed['configurations']
        self.assertEqual(len(configurations), 18)
        self.assertEqual({(item['shape'][0], item['humans']) for item in configurations},
                         {(size, humans) for size in (10, 20, 40)
                          for humans in (1, 2, 4, 6, 8, 10)})
        self.assertTrue(all(not item['paper_configuration'] for item in configurations))
        self.assertTrue(any(item['id'] == 'grid_20x20_k6_l20261107'
                            for item in configurations))

    def test_paper_suite_still_selects_the_original_eight_settings(self):
        listed = self.listed('--suite', 'paper')
        self.assertEqual(listed['suite'], 'paper')
        self.assertEqual(len(listed['configurations']), 8)
        self.assertTrue(all(item['paper_configuration']
                            for item in listed['configurations']))

    def test_a_twenty_by_twenty_six_human_case_and_multiple_layouts_are_selectable(self):
        listed = self.listed('--maps', '20', '--humans', '6', '--layout-seeds', '7,8')
        self.assertEqual([item['id'] for item in listed['configurations']],
                         ['grid_20x20_k6_l7', 'grid_20x20_k6_l8'])
        for item in listed['configurations']:
            self.assertEqual((item['shape'], item['humans'], item['horizon']),
                             ([20, 20], 6, 40))

    def test_invalid_or_incompatible_selection_is_rejected_without_planning(self):
        for arguments in (
            ('--maps', '30'), ('--maps', '10,10'), ('--humans', '0'),
            ('--humans', 'six'), ('--layout-seeds', '-1'),
            ('--layout-seeds', '7,7'), ('--suite', 'paper', '--maps', '20'),
            ('--suite', 'table5', '--layout-seeds', '7'),
        ):
            with self.subTest(arguments=arguments):
                completed = self.cli(*arguments, '--list-configs')
                self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
                self.assertIn('error:', completed.stderr)


class GridCsvIntegrationTests(unittest.TestCase):
    def setUp(self):
        for size in (10, 20, 40):
            try:
                configuration_source(f'grid_{size}x{size}_k1_l20261107')
            except FileNotFoundError:
                self.skipTest('Fetch pinned maps before grid-study integration checks')

    @staticmethod
    def config(names):
        return {'algorithm': 'dp', 'suite': 'grid', 'configurations': names,
                'rounds': 1, 'workers': 1, 'scenarios': 2, 'episodes': 1,
                'candidates': 2, 'seed': 900, 'horizon': 80}

    @staticmethod
    def availability():
        return {method: {'available': True} for method in METHODS if method != 'candidate'}

    def run_csv(self, names, output):
        return run_csv_study(self.config(names), output, trial_runner=fake_trial,
                             availability=self.availability())

    def test_default_grid_csv_has_all_methods_and_reproducible_human_layouts(self):
        names = select_configurations('grid')
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'grid.csv'
            result = self.run_csv(names, output)
            with output.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(set(Path(temporary).iterdir()),
                             {output, output.with_name('grid_overall.csv'),
                              output.with_name('grid_metric.json')})
        self.assertTrue(result['complete'])
        self.assertEqual(result['trials'], 18)
        self.assertEqual(len(rows), 108)
        self.assertEqual(sum(row['availability'] == 'available' for row in rows), 90)
        self.assertEqual(sum(row['method'] == 'DQN' for row in rows), 18)
        for index, name in enumerate(names):
            selected = [row for row in rows if row['configuration_id'] == name]
            self.assertEqual({row['method'] for row in selected},
                             {'DP', 'MPRL (repaired)', 'MDP', 'A*', 'RRT*', 'DQN'})
            problem = resolve_configuration(name, self.config(names))
            for row in selected:
                self.assertEqual(row['benchmark_suite'], 'grid')
                self.assertEqual(row['paper_configuration'].lower(), 'false')
                self.assertEqual(row['human_layout'], 'generated_nested')
                self.assertEqual(row['layout_seed'], '20261107')
                self.assertEqual(json.loads(row['human_starts_json']),
                                 [list(point) for point in problem.human_starts])
                self.assertEqual(json.loads(row['human_goals_json']),
                                 [list(point) for point in problem.human_goals])
                self.assertEqual((row['K'], row['map_rows'], row['map_cols'], row['horizon']),
                                 (str(len(problem.human_starts)), str(problem.shape[0]),
                                  str(problem.shape[1]), str(problem.horizon)))
                self.assertEqual((row['first_seed'], row['last_seed']),
                                 (str(900 + index), str(900 + index)))
                if row['method'] == 'DQN':
                    self.assertEqual(row['completed_trials'], '0')
                    self.assertEqual(row['status'], 'unavailable')
                    self.assertEqual(row['mean_physical_events'], '')
                    self.assertEqual(row['mean_planning_time_s'], '')
                else:
                    self.assertEqual((row['requested_trials'], row['completed_trials']), ('1', '1'))
                    self.assertEqual(row['status'], 'complete')
                    self.assertEqual(float(row['mean_physical_events']), index)

    def test_equal_k_maps_and_layout_seeds_remain_distinct_in_the_csv(self):
        names = select_configurations('grid', [6], map_sizes=[10, 20], layout_seeds=[7, 8])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'grid.csv'
            result = self.run_csv(names, output)
            with output.open(newline='') as stream:
                rows = [row for row in csv.DictReader(stream) if row['method'] == 'DP']
        self.assertTrue(result['complete'])
        self.assertEqual(len(rows), 4)
        self.assertEqual([row['configuration_id'] for row in rows], names)
        self.assertEqual([float(row['mean_physical_events']) for row in rows], [0., 1., 2., 3.])
        self.assertEqual([(row['map_rows'], row['K'], row['layout_seed']) for row in rows],
                         [('10', '6', '7'), ('10', '6', '8'),
                          ('20', '6', '7'), ('20', '6', '8')])
        self.assertNotEqual(rows[0]['human_starts_json'], rows[1]['human_starts_json'])
        self.assertNotEqual(rows[2]['human_starts_json'], rows[3]['human_starts_json'])


if __name__ == '__main__':
    unittest.main()
