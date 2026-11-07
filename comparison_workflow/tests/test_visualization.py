"""CSV plots must preserve configurations, missing methods and scoring units."""
import copy
import csv
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

from comparison_workflow.visualization import build_figure, group_results, load_results


def record(name='table5_40x40_k2', method='DP', **changes):
    table, size, humans = name.split('_')
    height, width = size.split('x')
    result = {
        'configuration_id': name, 'paper_table': table.removeprefix('table'),
        'K': humans.removeprefix('k'), 'map_rows': height, 'map_cols': width,
        'horizon': str(2 * int(height)), 'method': method,
        'availability': 'available', 'status': 'complete', 'study_status': 'complete',
        'synthetic_smoke': 'False', 'requested_trials': '100', 'completed_trials': '100',
        'mean_physical_events': '.2', 'physical_success_pct': '80',
        'mean_source_events': '.8', 'source_success_pct': '60',
        'goal_completion_pct': '95', 'mean_planning_time_s': '.01',
        'timing_mode': 'sequential', 'timing_source': 'fresh',
        'timing_scope': 'shared_forecast_allocation_plus_selection',
    }
    result.update({key: str(value) for key, value in changes.items()})
    return result


def write_rows(path, rows, *, padded=False):
    columns = list(rows[0])
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow([f' {name} ' if padded else name for name in columns])
        for row in rows:
            writer.writerow([f' {row.get(name, "")} ' if padded else row.get(name, '')
                             for name in columns])


class VisualizationCsvTests(unittest.TestCase):
    def load(self, rows, **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'results.csv'
            write_rows(path, rows, **kwargs)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            loaded = load_results(path)
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())
            return loaded

    def test_bom_and_padded_headers_and_values_are_normalized_without_editing_csv(self):
        loaded = self.load([record()], padded=True)
        self.assertEqual(loaded[0]['configuration_id'], 'table5_40x40_k2')
        self.assertEqual(loaded[0]['method'], 'DP')
        self.assertEqual(loaded[0]['K'], '2')
        self.assertEqual(loaded[0]['physical_success_pct'], '80')

    def test_unavailable_dqn_blanks_are_preserved_as_missing_values(self):
        missing = record('table4_10x10_k1', 'DQN',
                         availability='author_implementation_unavailable',
                         status='unavailable', completed_trials='0',
                         mean_physical_events='', physical_success_pct='',
                         mean_source_events='', source_success_pct='',
                         goal_completion_pct='', mean_planning_time_s='')
        loaded = self.load([record('table4_10x10_k1'), missing], padded=True)
        dqn = next(row for row in loaded if row['method'] == 'DQN')
        self.assertEqual(dqn['completed_trials'], '0')
        self.assertEqual(dqn['mean_physical_events'], '')
        self.assertEqual(dqn['mean_planning_time_s'], '')

    def test_legacy_csv_missing_configuration_columns_has_a_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'old.csv'
            path.write_text('method,trials,mean_physical_events\nDP,50,.26\n')
            with self.assertRaisesRegex(ValueError, 'configuration_id'):
                load_results(path)

    def test_duplicate_configuration_method_cells_are_not_silently_averaged(self):
        with self.assertRaisesRegex(ValueError, '[Dd]uplicate'):
            self.load([record(), record(mean_physical_events='.5')])

    def test_invalid_numbers_and_percentages_are_rejected(self):
        for changes in ({'mean_physical_events': 'NaN'},
                        {'mean_planning_time_s': 'inf'},
                        {'mean_physical_events': 'not a number'},
                        {'physical_success_pct': '101'},
                        {'goal_completion_pct': '-1'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.load([record(**changes)])

    def test_distinct_k1_map_sweep_and_human_sweep_have_numeric_order(self):
        shuffled = [
            record('table5_40x40_k10'), record('table4_40x40_k1'),
            record('table5_40x40_k2'), record('table4_10x10_k1'),
            record('table4_20x20_k1'), record('table5_40x40_k8'),
            record('table5_40x40_k4'), record('table5_40x40_k6'),
        ]
        groups = group_results(self.load(shuffled))
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0][2], ['table4_10x10_k1', 'table4_20x20_k1',
                                        'table4_40x40_k1'])
        self.assertEqual(groups[1][2], ['table5_40x40_k2', 'table5_40x40_k4',
                                        'table5_40x40_k6', 'table5_40x40_k8',
                                        'table5_40x40_k10'])


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional Matplotlib is not installed')
class VisualizationFigureTests(unittest.TestCase):
    def setUp(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, 'all')
        self.rows = [record(), record('table5_40x40_k4', mean_physical_events='.4',
                                     mean_source_events='1.0'),
                     record(method='MPRL', mean_physical_events='.3'),
                     record('table5_40x40_k4', 'MPRL', mean_physical_events='.5')]

    def test_scoring_selects_correct_values_and_preserves_percentage_units(self):
        physical = build_figure(self.rows, scoring='physical')
        source = build_figure(self.rows, scoring='source')
        physical_lines = {line.get_label(): line for line in physical.axes[0].lines}
        source_lines = {line.get_label(): line for line in source.axes[0].lines}
        self.assertEqual(list(physical_lines['DP'].get_ydata()), [.2, .4])
        self.assertEqual(list(source_lines['DP'].get_ydata()), [.8, 1.0])
        success = next(line for line in physical.axes[1].lines if line.get_label() == 'DP')
        self.assertEqual(list(success.get_ydata()), [80., 80.])
        self.assertEqual(physical.axes[3].get_yscale(), 'log')

    def test_missing_dqn_is_not_a_zero_curve_and_png_is_renderable(self):
        missing = record(method='DQN', availability='author_implementation_unavailable',
                         status='unavailable', completed_trials='0',
                         mean_physical_events='', physical_success_pct='',
                         mean_source_events='', source_success_pct='',
                         goal_completion_pct='', mean_planning_time_s='')
        figure = build_figure(self.rows + [missing])
        self.assertFalse(any(line.get_label() == 'DQN'
                             for axis in figure.axes for line in axis.lines))
        image = io.BytesIO()
        figure.savefig(image, format='png', dpi=60)
        self.assertTrue(image.getvalue().startswith(b'\x89PNG\r\n\x1a\n'))

    def test_partial_cached_parallel_metadata_is_visible_on_the_figure(self):
        rows = copy.deepcopy(self.rows)
        rows[0].update(study_status='incomplete', status='incomplete',
                       completed_trials='5', timing_source='cached_historical',
                       timing_mode='parallel_diagnostic')
        figure = build_figure(rows)
        text = ' '.join(item.get_text() for item in figure.texts).lower()
        self.assertIn('incomplete', text)
        self.assertIn('cached', text)
        self.assertIn('parallel', text)


if __name__ == '__main__':
    unittest.main()
