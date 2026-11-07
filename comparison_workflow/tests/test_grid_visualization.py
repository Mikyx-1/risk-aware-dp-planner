"""Generated map/K grids retain layout identity in curves and heatmaps."""
import csv
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

from comparison_workflow.visualization import (
    build_figure, build_heatmap, group_results, load_results, main,
)


def record(size=10, k=1, seed=17, method='DP', **changes):
    value = {
        'configuration_id': f'grid_{size}x{size}_k{k}_l{seed}',
        'benchmark_suite': 'grid', 'human_layout': 'seeded_grid',
        'layout_seed': str(seed), 'paper_table': '', 'K': str(k),
        'map_rows': str(size), 'map_cols': str(size), 'horizon': str(2*size),
        'method': method, 'availability': 'available', 'status': 'complete',
        'study_status': 'complete', 'requested_trials': '100', 'completed_trials': '100',
        'mean_physical_events': '0', 'mean_source_events': '.4',
        'physical_success_pct': '80' if seed == 17 else '60', 'source_success_pct': '40',
        'goal_completion_pct': '95', 'mean_planning_time_s': '.01',
        'timing_mode': 'sequential', 'timing_source': 'fresh',
        'timing_scope': 'shared_forecast_allocation_plus_selection',
    }
    value.update({key: str(item) for key, item in changes.items()})
    return value


def fixture():
    rows = []
    for seed in (17, 18):
        for size in (10, 20):
            for k in (1, 2):
                for method in ('DP', 'MPRL', 'DQN'):
                    if (seed, size, k, method) == (18, 20, 2, 'MPRL'):
                        continue
                    row = record(size, k, seed, method)
                    if method == 'DQN':
                        row.update(availability='author_implementation_unavailable',
                                   status='unavailable', completed_trials='0',
                                   mean_physical_events='', mean_source_events='',
                                   physical_success_pct='', source_success_pct='',
                                   goal_completion_pct='', mean_planning_time_s='')
                    rows.append(row)
    return rows


class GridGroupingTests(unittest.TestCase):
    def test_curve_groups_keep_each_map_layout_and_paper_family_separate(self):
        rows = [record(size, k, seed) for size in (10, 20)
                for seed in (17, 18) for k in (10, 2, 1)]
        paper = record(configuration_id='table5_40x40_k2', benchmark_suite='paper',
                       paper_table='5', human_layout='manuscript_first_k', layout_seed='',
                       map_rows='40', map_cols='40', horizon='80', K='2')
        groups = group_results(rows+[paper])
        self.assertEqual(len(groups), 5)
        grid = [group for group in groups if 'layout seed' in group[0]]
        self.assertEqual(len(grid), 4)
        for title, xlabel, names, values in grid:
            self.assertEqual(xlabel, 'Number of humans (K)')
            by_id = {row['configuration_id']: row for row in values}
            self.assertEqual([int(by_id[name]['K']) for name in names], [1, 2, 10])
            self.assertEqual(len({row['layout_seed'] for row in values}), 1)
            self.assertEqual(len({row['map_rows'] for row in values}), 1)

    def test_layout_seed_from_id_is_supported_but_conflicting_metadata_is_rejected(self):
        self.assertIn('layout seed 17', group_results([record(layout_seed='')])[0][0])
        with self.assertRaisesRegex(ValueError, 'differs'):
            group_results([record(layout_seed='18')])

    def test_csv_layout_identity_must_agree_across_methods(self):
        rows = [record(), record(method='MPRL', human_layout='other_layout')]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'results.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, 'Inconsistent configuration'):
                load_results(path)


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional Matplotlib is not installed')
class GridHeatmapTests(unittest.TestCase):
    def setUp(self):
        import matplotlib
        matplotlib.use('Agg')

    def test_shared_color_scale_and_separate_seed_rows_do_not_average(self):
        figure = build_heatmap(fixture())
        panels = [axis for axis in figure.axes if axis.images]
        self.assertEqual(len(panels), 6)
        images = [axis.images[0] for axis in panels]
        self.assertTrue(all(image.norm is images[0].norm for image in images))
        self.assertEqual((images[0].norm.vmin, images[0].norm.vmax), (0, 100))
        self.assertEqual(float(images[0].get_array()[0, 0]), 80)
        self.assertEqual(float(images[3].get_array()[0, 0]), 60)
        captions = ' '.join(text.get_text() for text in figure.texts)
        self.assertIn('layout seed 17', captions)
        self.assertIn('layout seed 18', captions)
        self.assertIn('no averaging', captions)

    def test_missing_cells_are_masked_and_genuine_zero_events_are_not(self):
        figure = build_heatmap(fixture(), metric='events')
        panels = [axis for axis in figure.axes if axis.images]
        self.assertEqual(float(panels[0].images[0].get_array()[0, 0]), 0)
        self.assertFalse(panels[0].images[0].get_array().mask[0, 0])
        self.assertTrue(panels[2].images[0].get_array().mask.all())
        self.assertTrue(panels[5].images[0].get_array().mask.all())
        self.assertTrue(panels[4].images[0].get_array().mask[1, 1])
        self.assertIn('—', [text.get_text() for text in panels[2].texts])

    def test_source_metric_and_log_time_are_explicit(self):
        source = build_heatmap(fixture(), scoring='source')
        self.assertEqual(float(source.axes[0].images[0].get_array()[0, 0]), 40)
        rows = fixture()
        rows[0]['mean_planning_time_s'] = '0'
        figure = build_heatmap(rows, metric='time')
        from matplotlib.colors import LogNorm
        self.assertIsInstance(figure.axes[0].images[0].norm, LogNorm)
        self.assertTrue(figure.axes[0].images[0].get_array().mask[0, 0])
        self.assertIn('0 s', [text.get_text() for text in figure.axes[0].texts])

    def test_grid_curves_still_use_numeric_k_and_separate_maps(self):
        figure = build_figure([record(size, k) for size in (10, 20) for k in (10, 2, 1)])
        self.assertEqual(len(figure.axes), 8)
        for axis in (figure.axes[0], figure.axes[4]):
            self.assertEqual(list(axis.lines[0].get_xdata()), [1, 2, 10])

    def test_heatmap_cli_default_does_not_replace_curve_output_and_formats_render(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'results.csv'
            rows = fixture()
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            curves = path.with_name('results_comparison.png')
            curves.write_bytes(b'existing curves')
            self.assertEqual(main([str(path), '--view', 'heatmap', '--dpi', '40']), 0)
            self.assertEqual(curves.read_bytes(), b'existing curves')
            self.assertTrue(path.with_name('results_heatmap_success.png').is_file())
            figure = build_heatmap(rows)
            for extension in ('svg', 'pdf'):
                stream = io.BytesIO()
                figure.savefig(stream, format=extension, dpi=40)
                self.assertGreater(len(stream.getvalue()), 1000)

    def test_heatmap_rejects_duplicate_cells_instead_of_averaging(self):
        with self.assertRaisesRegex(ValueError, 'Multiple configurations'):
            build_heatmap([record(), record(configuration_id='grid_custom_k1_l17')])


if __name__ == '__main__':
    unittest.main()
