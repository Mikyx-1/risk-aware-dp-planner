"""Shared-axis method comparisons must retain measured values and pairing."""
import copy
import csv
import hashlib
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from comparison_workflow import visualization


def record(size=10, k=1, seed=17, method='DP', **changes):
    row = {
        'configuration_id': f'grid_{size}x{size}_k{k}_l{seed}',
        'benchmark_suite': 'grid', 'human_layout': 'generated_nested',
        'layout_seed': str(seed), 'paper_table': '', 'K': str(k),
        'map_rows': str(size), 'map_cols': str(size), 'horizon': str(2*size),
        'method': method, 'availability': 'available', 'status': 'complete',
        'study_status': 'complete', 'requested_trials': '100', 'completed_trials': '100',
        'first_seed': str(1000+k), 'last_seed': str(1099+k),
        'mean_physical_events': '.1', 'mean_source_events': '.3',
        'physical_success_pct': '90', 'source_success_pct': '75',
        'goal_completion_pct': '100', 'mean_planning_time_s': '.02',
        'timing_mode': 'sequential', 'timing_source': 'fresh',
        'timing_scope': 'shared_forecast_allocation_plus_selection',
    }
    row.update({key: str(value) for key, value in changes.items()})
    return row


def fixture(sizes=(10, 20, 40), seeds=(17,)):
    rows = []
    for seed in seeds:
        for size in sizes:
            for index, k in enumerate((1, 2, 10)):
                rows.append(record(size, k, seed,
                                   physical_success_pct=(90, 80, 65)[index],
                                   source_success_pct=(75, 65, 55)[index],
                                   mean_physical_events=(.1, .2, .4)[index],
                                   mean_planning_time_s=(.02, .03, .04)[index]))
                rows.append(record(size, k, seed, 'MPRL',
                                   physical_success_pct=(85, 82, 60)[index],
                                   source_success_pct=(80, 60, 55)[index],
                                   mean_physical_events=(.2, .1, .8)[index],
                                   mean_planning_time_s=(.04, .01, .08)[index]))
                rows.append(record(size, k, seed, 'A*',
                                   physical_success_pct=(50, 45, 40)[index]))
                rows.append(record(size, k, seed, 'DQN',
                                   availability='author_implementation_unavailable',
                                   status='unavailable', completed_trials='0',
                                   mean_physical_events='', mean_source_events='',
                                   physical_success_pct='', source_success_pct='',
                                   goal_completion_pct='', mean_planning_time_s=''))
    return rows


def method_lines(axis):
    return {line.get_label(): line for line in axis.lines
            if not line.get_label().startswith('_')}


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional Matplotlib is not installed')
class ComparisonViewTests(unittest.TestCase):
    def setUp(self):
        import matplotlib
        matplotlib.use('Agg')

    def test_map_panels_share_scales_and_methods_have_consistent_colors(self):
        figure = visualization.build_comparison(list(reversed(fixture())))
        self.assertEqual(len(figure.axes), 3)
        reference = method_lines(figure.axes[0])
        self.assertEqual(set(reference), {'DP', 'MPRL', 'A*'})
        for axis in figure.axes:
            lines = method_lines(axis)
            self.assertEqual(list(lines['DP'].get_xdata()), [1, 2, 10])
            self.assertEqual(list(lines['DP'].get_ydata()), [90, 80, 65])
            self.assertEqual(axis.get_ylim(), figure.axes[0].get_ylim())
            for method in reference:
                self.assertEqual(lines[method].get_color(), reference[method].get_color())
        self.assertIn('DQN', ' '.join(item.get_text() for item in figure.texts))

    def test_success_gaps_are_percentage_points_with_both_wins_and_losses(self):
        figure = visualization.build_gap(fixture())
        self.assertEqual(len(figure.axes), 3)
        for axis in figure.axes:
            lines = method_lines(axis)
            self.assertNotIn('DP', lines)
            self.assertEqual(list(lines['MPRL'].get_ydata()), [5, -2, 5])
            self.assertEqual(list(lines['A*'].get_ydata()), [40, 35, 25])
            self.assertEqual(axis.get_ylim(), figure.axes[0].get_ylim())
            self.assertLess(axis.get_ylim()[0], 0)
            self.assertGreater(axis.get_ylim()[1], 0)
            self.assertTrue(any(all(float(y) == 0 for y in line.get_ydata())
                                for line in axis.lines))

    def test_lower_is_better_gaps_reverse_subtraction_and_keep_negative_times(self):
        for metric, expected in (('events', [.1, -.1, .4]),
                                 ('time', [.02, -.02, .04])):
            with self.subTest(metric=metric):
                figure = visualization.build_gap(fixture(sizes=(20,)), metric=metric)
                axis = figure.axes[0]
                values = method_lines(axis)['MPRL'].get_ydata()
                for actual, target in zip(values, expected):
                    self.assertAlmostEqual(float(actual), target)
                self.assertEqual(axis.get_yscale(), 'linear')
        times = visualization.build_comparison(fixture(sizes=(20,)), metric='time')
        self.assertEqual(times.axes[0].get_yscale(), 'log')

    def test_source_scoring_uses_source_rates_for_both_views(self):
        rows = fixture(sizes=(20,))
        comparison = visualization.build_comparison(rows, scoring='source')
        gap = visualization.build_gap(rows, scoring='source')
        self.assertEqual(list(method_lines(comparison.axes[0])['DP'].get_ydata()),
                         [75, 65, 55])
        self.assertEqual(list(method_lines(gap.axes[0])['MPRL'].get_ydata()), [-5, 5, 0])

    def test_missing_metric_or_method_creates_a_gap_instead_of_a_zero(self):
        rows = fixture(sizes=(20,))
        rows = [row for row in rows if not (row['K'] == '2' and row['method'] == 'MPRL')]
        rows[0]['physical_success_pct'] = ''
        for builder in (visualization.build_comparison, visualization.build_gap):
            with self.subTest(builder=builder.__name__):
                figure = builder(rows)
                values = method_lines(figure.axes[0])['MPRL'].get_ydata()
                self.assertTrue(math.isnan(float(values[1])))
                if builder is visualization.build_gap:
                    self.assertTrue(math.isnan(float(values[0])))
                self.assertTrue(math.isfinite(float(values[2])))

    def test_layout_seeds_deadlines_and_paper_families_are_not_averaged(self):
        rows = fixture(sizes=(10, 20), seeds=(17, 18))
        for row in rows:
            if row['layout_seed'] == '18' and row['method'] == 'DP':
                row['physical_success_pct'] = '50'
        figure = visualization.build_comparison(rows)
        self.assertEqual(len(figure.axes), 4)
        first_values = [float(method_lines(axis)['DP'].get_ydata()[0]) for axis in figure.axes]
        self.assertEqual(sorted(first_values), [50, 50, 90, 90])

        rows = fixture(sizes=(20,))
        extra = [record(20, method=method, horizon=99,
                        configuration_id='grid_20x20_k1_h99_l17')
                 for method in ('DP', 'MPRL')]
        self.assertEqual(len(visualization.build_gap(rows+extra).axes), 2)

        paper = []
        for table, k in ((4, 1), (5, 2)):
            for method in ('DP', 'MPRL'):
                paper.append(record(40, k, method=method, benchmark_suite='paper',
                                    configuration_id=f'table{table}_40x40_k{k}',
                                    paper_table=table, layout_seed='',
                                    human_layout='crossing' if table == 4 else 'manuscript'))
        self.assertEqual(len(visualization.build_comparison(paper).axes), 2)

    def test_gap_rejects_missing_dp_or_different_trial_counts_and_seed_ranges(self):
        with self.assertRaises(ValueError):
            visualization.build_gap([row for row in fixture() if row['method'] != 'DP'])
        for changes in ({'completed_trials': '99'}, {'first_seed': '9999'},
                        {'last_seed': '9999'}):
            rows = fixture(sizes=(20,))
            rows[1].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                visualization.build_gap(rows)

    def test_equal_count_partial_runs_remain_visible_and_inputs_are_not_mutated(self):
        rows = fixture(sizes=(20,))
        for row in rows:
            if row['method'] != 'DQN':
                row.update(completed_trials='50', last_seed=str(int(row['first_seed'])+49),
                           study_status='incomplete', status='incomplete')
        before = copy.deepcopy(rows)
        figure = visualization.build_gap(rows)
        self.assertEqual(rows, before)
        self.assertIn('incomplete', ' '.join(item.get_text() for item in figure.texts).lower())

    def test_cli_saves_both_views_without_changing_the_csv_or_existing_overview(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'results.csv'
            rows = fixture(sizes=(10, 20))
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            old = path.with_name('results_comparison.png')
            old.write_bytes(b'existing overview')
            for view in ('comparison', 'gap'):
                output = path.with_name(f'results_{view}_success.png')
                self.assertEqual(visualization.main([
                    str(path), '--view', view, '--metric', 'success',
                    '--dpi', '35']), 0)
                self.assertTrue(output.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(old.read_bytes(), b'existing overview')


if __name__ == '__main__':
    unittest.main()
