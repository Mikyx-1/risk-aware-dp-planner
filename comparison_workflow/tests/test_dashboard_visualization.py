"""Merged comparison figures retain each metric, scale and experiment."""
import csv
import hashlib
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from comparison_workflow import visualization
from comparison_workflow.tests.test_comparison_views import fixture, method_lines


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional Matplotlib is not installed')
class DashboardVisualizationTests(unittest.TestCase):
    def setUp(self):
        import matplotlib
        matplotlib.use('Agg')

    def test_four_metric_rows_keep_values_and_shared_scales_with_one_legend(self):
        figure = visualization.build_dashboard(fixture())
        self.assertEqual(len(figure.axes), 12)
        self.assertEqual(len(figure.legends), 1)
        for index in range(3):
            success, gap, events, timing = [figure.axes[index+offset] for offset in (0, 3, 6, 9)]
            self.assertEqual(list(method_lines(success)['DP'].get_xdata()), [1, 2, 10])
            self.assertEqual(list(method_lines(success)['DP'].get_ydata()), [90, 80, 65])
            self.assertEqual(list(method_lines(gap)['MPRL'].get_ydata()), [5, -2, 5])
            self.assertNotIn('DP', method_lines(gap))
            self.assertEqual(list(method_lines(events)['DP'].get_ydata()), [.1, .2, .4])
            self.assertEqual(list(method_lines(timing)['DP'].get_ydata()), [.02, .03, .04])
            self.assertEqual(timing.get_yscale(), 'log')
            for offset in (0, 3, 6, 9):
                self.assertEqual(figure.axes[index+offset].get_ylim(), figure.axes[offset].get_ylim())
        self.assertIn('DQN', ' '.join(text.get_text() for text in figure.texts))

    def test_source_metrics_and_linear_times_propagate_to_the_dashboard(self):
        figure = visualization.build_dashboard(fixture(sizes=(20,)), scoring='source', time_scale='linear')
        self.assertEqual(len(figure.axes), 4)
        self.assertEqual(list(method_lines(figure.axes[0])['DP'].get_ydata()), [75, 65, 55])
        self.assertEqual(list(method_lines(figure.axes[1])['MPRL'].get_ydata()), [-5, 5, 0])
        self.assertEqual(list(method_lines(figure.axes[2])['DP'].get_ydata()), [.3, .3, .3])
        self.assertEqual(figure.axes[3].get_yscale(), 'linear')

    def test_layout_seeds_keep_individual_results_instead_of_being_averaged(self):
        rows = fixture(sizes=(10, 20), seeds=(17, 18))
        for row in rows:
            if row['layout_seed'] == '18' and row['method'] == 'DP':
                row['physical_success_pct'] = '50'
        figure = visualization.build_dashboard(rows)
        self.assertEqual(len(figure.axes), 16)
        curves = [tuple(method_lines(axis)['DP'].get_ydata())
                  for axis in figure.axes if 'DP' in method_lines(axis)]
        self.assertEqual(curves.count((90, 80, 65)), 2)
        self.assertEqual(curves.count((50, 50, 50)), 2)

    def test_missing_baselines_leave_gaps_and_mismatched_trials_are_rejected(self):
        rows = [row for row in fixture(sizes=(20,))
                if not (row['K'] == '2' and row['method'] == 'MPRL')]
        figure = visualization.build_dashboard(rows)
        for axis in figure.axes:
            self.assertTrue(math.isnan(float(method_lines(axis)['MPRL'].get_ydata()[1])))
        for changes in ({'completed_trials': '99'}, {'first_seed': '9999'}):
            rows = fixture(sizes=(20,))
            rows[1].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                visualization.build_dashboard(rows)

    def test_cli_defaults_to_one_dashboard_and_keeps_the_input_and_existing_plots(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'results.csv'
            rows = fixture(sizes=(10, 20))
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            existing = path.with_name('results_comparison_success.png')
            existing.write_bytes(b'previous figure')
            self.assertEqual(visualization.main([str(path), '--dpi', '30']), 0)
            output = path.with_name('results_dashboard.png')
            self.assertTrue(output.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
            self.assertEqual(existing.read_bytes(), b'previous figure')
            self.assertEqual(len(list(Path(folder).glob('*dashboard*'))), 1)
            self.assertEqual({item.name for item in Path(folder).glob('*.png')},
                             {'results_dashboard.png', 'results_comparison_success.png'})


if __name__ == '__main__':
    unittest.main()
