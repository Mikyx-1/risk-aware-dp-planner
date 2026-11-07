"""Extra map-by-human experiments need frozen, valid and nested layouts."""
import random
import unittest

import numpy as np

from comparison_workflow.configurations import (
    GRID_CONFIGURATIONS, GRID_LAYOUT_VERSION, PAPER_CONFIGURATIONS,
    _grid_humans, configuration_details, configuration_source,
    resolve_configuration, select_configurations,
)


class GridConfigurationTests(unittest.TestCase):
    def test_default_grid_is_the_full_eighteen_cell_cross_product(self):
        names = select_configurations('grid')
        self.assertEqual(tuple(names), GRID_CONFIGURATIONS)
        self.assertEqual(len(names), 18)
        self.assertEqual(len(set(names)), 18)
        self.assertEqual({(tuple(configuration_details(name)['shape']),
                           configuration_details(name)['humans']) for name in names},
                         {((size, size), k) for size in (10, 20, 40)
                          for k in (1, 2, 4, 6, 8, 10)})
        self.assertEqual(tuple(select_configurations('paper')), PAPER_CONFIGURATIONS)

    def test_all_default_geometries_and_human_pairs_are_valid(self):
        for name in select_configurations('grid'):
            with self.subTest(name=name):
                problem = resolve_configuration(name)
                metadata = configuration_details(name)
                self.assertEqual(problem.shape, tuple(metadata['shape']))
                self.assertEqual(problem.horizon, problem.shape[0]*2)
                self.assertEqual(len(problem.human_starts), metadata['humans'])
                self.assertEqual(len(problem.human_goals), metadata['humans'])
                points = problem.human_starts+problem.human_goals
                self.assertEqual(len(points), len(set(points)))
                self.assertTrue(set(points).issubset(problem.allowed_states))
                self.assertNotIn(problem.start, points)
                self.assertNotIn(problem.goal, points)

    def test_twenty_by_twenty_with_six_humans_has_a_frozen_layout(self):
        name = 'grid_20x20_k6_l20261107'
        problem = resolve_configuration(name)
        self.assertEqual(problem.human_starts, (
            (18, 11), (11, 6), (16, 0), (9, 10), (0, 5), (1, 2)))
        self.assertEqual(problem.human_goals, (
            (1, 13), (12, 2), (9, 7), (13, 19), (17, 6), (13, 0)))
        self.assertEqual(problem.horizon, 40)
        details = configuration_details(name)
        self.assertFalse(details['paper_configuration'])
        self.assertIsNone(details['paper_table'])
        self.assertEqual(details['benchmark_suite'], 'grid')
        self.assertEqual(details['layout_seed'], 20261107)
        self.assertEqual(details['layout_generation'], GRID_LAYOUT_VERSION)
        self.assertEqual(details['layout_max_humans'], 10)
        self.assertEqual(details['methods_in_paper'], [])
        self.assertIn('dqn', details['comparison_methods'])

    def test_increasing_k_takes_the_same_base_layout_prefix(self):
        for size in (10, 20, 40):
            full = resolve_configuration(f'grid_{size}x{size}_k10_l20261107')
            for k in range(1, 11):
                partial = resolve_configuration(f'grid_{size}x{size}_k{k}_l20261107')
                self.assertEqual(partial.human_starts, full.human_starts[:k])
                self.assertEqual(partial.human_goals, full.human_goals[:k])

    def test_layout_seed_is_reproducible_and_does_not_consume_global_rng(self):
        before_python, before_numpy = random.getstate(), np.random.get_state()
        first = resolve_configuration('grid_20x20_k6_l20261107')
        second = resolve_configuration('grid_20x20_k6_l20261107')
        different = resolve_configuration('grid_20x20_k6_l20261108')
        self.assertEqual(first.baseline_config(), second.baseline_config())
        self.assertNotEqual((first.human_starts, first.human_goals),
                            (different.human_starts, different.human_goals))
        self.assertEqual(before_python, random.getstate())
        after_numpy = np.random.get_state()
        self.assertEqual(before_numpy[0], after_numpy[0])
        np.testing.assert_array_equal(before_numpy[1], after_numpy[1])
        self.assertEqual(before_numpy[2:], after_numpy[2:])

    def test_map_human_and_layout_seed_filters_preserve_explicit_order(self):
        names = select_configurations('grid', [6, 2], map_sizes=[20, 10],
                                      layout_seeds=[7, 8])
        self.assertEqual(names, [f'grid_{size}x{size}_k{k}_l{seed}'
                                 for size in (20, 10) for seed in (7, 8) for k in (6, 2)])
        self.assertEqual(len(names), 8)
        self.assertEqual(select_configurations('grid', [6], map_sizes=[20],
                                               layout_seeds=[0]), ['grid_20x20_k6_l0'])

    def test_grid_reuses_verified_maps_and_preserves_explicit_overrides(self):
        name = 'grid_20x20_k6_l20261107'
        self.assertEqual(configuration_source(name),
                         configuration_source('table4_20x20_k1'))
        problem = resolve_configuration(name, {
            'horizon_override': 42, 'scenarios': 17, 'episodes': 29})
        self.assertEqual((problem.horizon, problem.scenarios, problem.episodes), (42, 17, 29))
        self.assertEqual(problem.obstacles, resolve_configuration('table4_20x20_k1').obstacles)

    def test_connected_component_sampling_excludes_unreachable_cells(self):
        # x=6 forms a complete wall. There are enough cells on the robot's side
        # for ten pairs, so the disconnected right-hand side must be ignored.
        obstacles = {(6, y) for y in range(6)}
        starts, goals = _grid_humans((6, 10), obstacles, (0, 0), (5, 5), 17)
        self.assertEqual(len(starts+goals), 20)
        self.assertTrue(all(x < 6 for x, _ in starts+goals))
        with self.assertRaisesRegex(ValueError, 'disconnected'):
            _grid_humans((6, 10), obstacles, (0, 0), (9, 5), 17)
        with self.assertRaisesRegex(ValueError, 'too few'):
            _grid_humans((3, 3), set(), (0, 0), (2, 2), 17)

    def test_invalid_grid_selections_and_ids_fail_explicitly(self):
        for kwargs in (
            {'map_sizes': []}, {'map_sizes': [20, 20]}, {'map_sizes': [30]},
            {'map_sizes': [True]}, {'humans': []}, {'humans': [6, 6]},
            {'humans': [0]}, {'humans': [11]}, {'humans': [True]},
            {'layout_seeds': []}, {'layout_seeds': [1, 1]},
            {'layout_seeds': [-1]}, {'layout_seeds': [2**32]}, {'layout_seeds': [True]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_configurations('grid', **kwargs)
        for suite in ('paper', 'table5', 'extended'):
            with self.subTest(suite=suite), self.assertRaises(ValueError):
                select_configurations(suite, map_sizes=[20])
        for name in ('grid_20x10_k6_l7', 'grid_30x30_k6_l7',
                     'grid_20x20_k0_l7', 'grid_20x20_k11_l7',
                     'grid_20x20_k6_l-1', 'grid_20x20_k6_l4294967296'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Unknown'):
                configuration_details(name)


if __name__ == '__main__':
    unittest.main()
