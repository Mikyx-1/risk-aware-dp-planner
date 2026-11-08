"""Configuration, timing and missing-baseline integrity in the single CSV."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from comparison_workflow.csv_output import METHODS, write_comparison_csv


def outcome(*, contacts=0, goal=True, status='planned'):
    value = {'conflicts': contacts, 'success': int(goal and contacts == 0),
             'reached_goal': goal, 'reward': 2.}
    return {'status': status, 'path_steps': 18 if goal else 0,
            'planned_steps': 18 if goal else 0, 'physical': dict(value),
            'source': dict(value), 'planning_wall_seconds': .2, 'planning_cpu_seconds': .18}


class CsvOutputTests(unittest.TestCase):
    def setUp(self):
        self.names = ['table4_10x10_k1', 'table4_20x20_k1']
        self.manifest = {'status': 'complete', 'coverage_complete': True,
            'missing_paper_methods': ['dqn'], 'config': {'configurations': self.names,
                'algorithm': 'dp', 'rounds': 2, 'seed': 101, 'workers': 1,
                'episodes': 4000, 'scenarios': 2000, 'candidates': 2000, 'horizon': 80}}
        self.rows = []
        for index, name in enumerate(self.names):
            for seed in range(101 + 2 * index, 103 + 2 * index):
                self.rows.append({'configuration_id': name, 'humans': 1, 'seed': seed,
                    'results': {method: outcome(contacts=index) for method in METHODS}})

    def export(self, rows=None, manifest=None):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'results.csv'
            write_comparison_csv(target, self.rows if rows is None else rows,
                                 self.manifest if manifest is None else manifest)
            self.assertEqual([path.name for path in Path(folder).iterdir()], ['results.csv'])
            with target.open(newline='') as stream:
                return list(csv.DictReader(stream))

    def test_separate_k1_maps_have_native_deadlines_and_explicit_percentages(self):
        records = self.export()
        self.assertEqual(len(records), 12)
        dp = [row for row in records if row['method'] == 'DP']
        self.assertEqual([(row['K'], row['map_rows'], row['map_cols'], row['horizon'])
                          for row in dp], [('1', '10', '10', '20'), ('1', '20', '20', '40')])
        self.assertEqual([float(row['physical_success_pct']) for row in dp], [100., 0.])
        self.assertEqual([(row['first_seed'], row['last_seed']) for row in dp], [('101', '102'), ('103', '104')])
        self.assertTrue(all(row['status'] == 'complete' for row in dp))

    def test_missing_dqn_has_no_fabricated_metrics(self):
        dqn = [row for row in self.export() if row['method'] == 'DQN']
        self.assertEqual(len(dqn), 2)
        for row in dqn:
            self.assertEqual(row['status'], 'unavailable')
            self.assertEqual(row['completed_trials'], '0')
            self.assertEqual(row['mean_physical_events'], '')
            self.assertEqual(row['mean_planning_time_s'], '')
            self.assertEqual(row['overall_score'], '')
            self.assertEqual(row['overall_score_status'], 'unavailable')

    def test_score_uses_raw_completed_routes_and_keeps_failure_denominators(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            row['shortest_path_steps'] = 18
        rows[0]['results']['candidate'] = outcome(goal=False, status='no_path')
        dp = next(row for row in self.export(rows) if row['method'] == 'DP')
        self.assertEqual(float(dp['mean_completed_path_steps']), 18.)
        self.assertEqual(float(dp['utility_safe_success']), .5)
        self.assertEqual(float(dp['utility_completion']), .5)
        self.assertEqual(float(dp['utility_path_efficiency']), 1.)
        self.assertAlmostEqual(float(dp['overall_score']), 100 * .5 ** .65 * (1 / 3) ** .01)
        self.assertEqual(dp['overall_score_status'], 'complete')
        self.assertEqual(float(dp['planning_budget_seconds']), .1)
        self.assertEqual(json.loads(dp['score_weights_json']), dict(safe_success=.50, completion=.15,
            collision_avoidance=.25, path_efficiency=.09, planning_efficiency=.01))

    def test_missing_geometry_and_incomplete_studies_have_no_scores(self):
        records = self.export()
        available = [row for row in records if row['availability'] == 'available']
        self.assertTrue(all(row['overall_score'] == '' for row in available))
        self.assertTrue(all(row['overall_score_status'] == 'geometry_unavailable' for row in available))
        rows = copy.deepcopy(self.rows[:1])
        rows[0]['shortest_path_steps'] = 18
        manifest = copy.deepcopy(self.manifest)
        manifest['status'] = 'failed'
        records = self.export(rows, manifest)
        self.assertTrue(all(row['overall_score'] == '' for row in records))
        self.assertTrue(all(row['overall_score_status'] == 'incomplete'
                            for row in records if row['availability'] == 'available'))

    def test_recorded_baseline_exception_stays_in_denominators_with_reason(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            row['shortest_path_steps'] = 18
        failure = outcome(goal=False, status='no_path')
        failure['provenance'] = {'planning_failure': {
            'stage': 'candidate_generation', 'exception': 'KeyError',
            'reason': 'missing_q_state', 'state_kind': 'obstacle', 'message': '(1, 1)'}}
        rows[0]['results']['mprl'] = failure
        record = next(row for row in self.export(rows) if row['method'] == 'MPRL')
        self.assertEqual(record['completed_trials'], '2')
        self.assertEqual(record['no_path_trials'], '1')
        self.assertEqual(record['planning_failure_trials'], '1')
        self.assertEqual(float(record['goal_completion_pct']), 50.)
        self.assertEqual(float(record['physical_success_pct']), 50.)
        reasons = json.loads(record['planning_failure_reasons_json'])
        self.assertEqual(reasons, {'candidate_generation/KeyError/obstacle: (1, 1)': 1})

    def test_inconsistent_geometry_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['shortest_path_steps'] = 18
        rows[1]['shortest_path_steps'] = 20
        with self.assertRaisesRegex(ValueError, 'Inconsistent shortest-path'):
            self.export(rows)

    def test_parallel_and_cached_scores_keep_provenance_labels(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            row['shortest_path_steps'] = 18
        manifest = copy.deepcopy(self.manifest)
        manifest['config']['workers'] = 2
        records = self.export(rows, manifest)
        self.assertTrue(all(row['overall_score_status'] == 'parallel_diagnostic'
                            for row in records if row['availability'] == 'available'))
        for row in rows:
            row['cache_hit'] = True
        records = self.export(rows, manifest)
        self.assertEqual(next(row for row in records if row['method'] == 'A*')['overall_score_status'],
                         'parallel_and_cached')

    def test_failure_remains_in_success_denominator_and_timing_is_honest(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['results']['candidate'] = outcome(goal=False, status='no_path')
        for row in rows:
            row['cache_hit'] = True
            row['results']['candidate'].update(uses_shared_forecasts=True,
                shared_forecast_wall_seconds=.1, selection_wall_seconds=.1)
        manifest = copy.deepcopy(self.manifest)
        manifest['config']['workers'] = 4
        records = self.export(rows, manifest)
        dp = next(row for row in records if row['method'] == 'DP')
        self.assertEqual(float(dp['physical_success_pct']), 50.)
        self.assertEqual(float(dp['goal_completion_pct']), 50.)
        self.assertEqual(dp['no_path_trials'], '1')
        self.assertEqual(dp['timing_mode'], 'parallel_diagnostic')
        self.assertEqual(dp['timing_source'], 'fresh_selection_with_cached_forecast')
        self.assertEqual(dp['timing_scope'], 'shared_forecast_allocation_plus_selection')
        astar = next(row for row in records if row['method'] == 'A*')
        self.assertEqual(astar['timing_source'], 'cached_historical')

    def test_partial_study_cannot_look_complete(self):
        manifest = copy.deepcopy(self.manifest)
        manifest.update(status='failed', run_error='Planner failed')
        records = self.export(self.rows[:1], manifest)
        self.assertTrue(all(row['study_status'] == 'incomplete' for row in records))
        self.assertTrue(all(row['status'] in ('incomplete', 'unavailable') for row in records))
        empty = next(row for row in records if row['configuration_id'] == self.names[1] and row['method'] == 'DP')
        self.assertEqual(empty['completed_trials'], '0')
        self.assertEqual(empty['mean_physical_events'], '')

    def test_wrong_seed_cannot_claim_a_complete_study(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['seed'] = 999
        records = self.export(rows)
        self.assertTrue(all(row['study_status'] == 'incomplete' for row in records))
        self.assertTrue(all(row['status'] in ('incomplete', 'unavailable') for row in records))

    def test_smoke_records_actual_small_grid_and_deadline(self):
        manifest = {'status': 'complete', 'coverage_complete': True,
                    'config': {'smoke': True, 'humans': [2], 'rounds': 1, 'horizon': 8}}
        rows = [{'humans': 2, 'seed': 1, 'results': {method: outcome() for method in METHODS}}]
        records = self.export(rows, manifest)
        self.assertEqual((records[0]['map_rows'], records[0]['map_cols'], records[0]['horizon']), ('3', '4', '8'))
        self.assertEqual(records[0]['synthetic_smoke'], 'True')

    def test_duplicate_pairs_and_existing_destination_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'results.csv'
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                write_comparison_csv(target, [self.rows[0], self.rows[0]], self.manifest)
            self.assertFalse(target.exists())
            target.write_text('existing data')
            with self.assertRaises(FileExistsError):
                write_comparison_csv(target, self.rows, self.manifest)
            self.assertEqual(target.read_text(), 'existing data')


if __name__ == '__main__':
    unittest.main()
