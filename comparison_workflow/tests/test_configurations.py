"""Published scenarios must preserve map geometry, human layout and budgets."""
from pathlib import Path
import shutil
import tempfile
import unittest

from comparison_workflow.configurations import (
    EXTENDED_CONFIGURATIONS, PAPER_CONFIGURATIONS, configuration_details,
    configuration_source, resolve_configuration, select_configurations,
)


class ConfigurationTests(unittest.TestCase):
    def require_maps(self, *sizes):
        for size in sizes or (10, 20, 40):
            try:
                configuration_source(f'table4_{size}x{size}_k1')
            except FileNotFoundError:
                self.skipTest('Fetch pinned author maps before checking their geometry')

    def test_exact_paper_and_extended_suites(self):
        paper = select_configurations('paper')
        self.assertEqual(len(paper), 8)
        self.assertEqual(tuple(paper), PAPER_CONFIGURATIONS)
        self.assertTrue(all(configuration_details(name)['paper_configuration'] for name in paper))
        extended = select_configurations('extended')
        self.assertEqual(len(extended), 13)
        self.assertEqual(len(extended), len(set(extended)))
        self.assertEqual(tuple(extended), EXTENDED_CONFIGURATIONS)
        self.assertEqual([configuration_details(name)['humans'] for name in extended[3:]],
                         list(range(1, 11)))
        self.assertEqual(set(extended) - set(paper),
                         {f'table5_40x40_k{k}' for k in (1, 3, 5, 7, 9)})

    def test_every_table4_size_uses_crossing_human_and_native_deadline(self):
        self.require_maps()
        for size in (10, 20, 40):
            with self.subTest(size=size):
                p = resolve_configuration(f'table4_{size}x{size}_k1', {'horizon': 80})
                self.assertEqual(p.shape, (size, size))
                self.assertEqual(p.start, (0, 0))
                self.assertEqual(p.goal, (size - 1, size - 1))
                self.assertEqual(p.human_starts, ((size - 1, 0),))
                self.assertEqual(p.human_goals, ((0, size - 1),))
                self.assertEqual(p.horizon, size * 2)
                self.assertTrue(p.obstacles)
                self.assertTrue(set(p.human_starts + p.human_goals).issubset(p.allowed_states))

    def test_k1_map_size_and_human_prefix_scenarios_are_distinct(self):
        self.require_maps(40)
        crossing = resolve_configuration('table4_40x40_k1')
        prefix = resolve_configuration('table5_40x40_k1')
        self.assertEqual(crossing.obstacles, prefix.obstacles)
        self.assertEqual(prefix.human_starts, ((30, 39),))
        self.assertEqual(prefix.human_goals, ((6, 39),))
        self.assertNotEqual(crossing.baseline_config(), prefix.baseline_config())

    def test_table5_retains_manuscript_human_order(self):
        self.require_maps(40)
        full = resolve_configuration('table5_40x40_k10')
        self.assertEqual(full.human_starts, (
            (30, 39), (39, 0), (4, 2), (1, 37), (29, 31),
            (2, 33), (14, 4), (21, 8), (30, 10), (33, 12)))
        for count in range(1, 11):
            p = resolve_configuration(f'table5_40x40_k{count}')
            self.assertEqual(p.human_starts, full.human_starts[:count])
            self.assertEqual(p.human_goals, full.human_goals[:count])
            self.assertEqual(p.horizon, 80)

    def test_explicit_budget_override_and_algorithm_settings(self):
        self.require_maps(10)
        p = resolve_configuration('table4_10x10_k1', {
            'scenarios': 17, 'episodes': 29, 'horizon_override': 22})
        self.assertEqual((p.scenarios, p.episodes, p.horizon), (17, 29, 22))

    def test_integer_human_counts_and_default_table5_selection(self):
        self.assertEqual(select_configurations(),
                         [f'table5_40x40_k{k}' for k in (2, 4, 6, 8, 10)])
        self.assertEqual(select_configurations(humans=range(1, 11)),
                         [f'table5_40x40_k{k}' for k in range(1, 11)])
        for invalid in ([], [1, 1], [0], [11], [True], [1.0]):
            with self.subTest(counts=invalid), self.assertRaises(ValueError):
                select_configurations(humans=invalid)
        with self.assertRaises(ValueError):
            select_configurations('paper', [1])

    def test_explicit_source_cache_is_verified_without_fallback(self):
        self.require_maps(10)
        info = configuration_source('table4_10x10_k1')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                resolve_configuration('table4_10x10_k1', source_dir=root)
            target = root / 'c5e974d4/yaml/10x10.yaml'
            target.parent.mkdir(parents=True)
            shutil.copyfile(info['local_path'], target)
            p = resolve_configuration('table4_10x10_k1', source_dir=root)
            self.assertEqual(p.shape, (10, 10))
            target.write_bytes(target.read_bytes() + b'\n# changed map\n')
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                resolve_configuration('table4_10x10_k1', source_dir=root)

    def test_unknown_configuration_and_suite_are_explicit_errors(self):
        with self.assertRaisesRegex(ValueError, 'Unknown benchmark configuration'):
            resolve_configuration('table4_30x30_k1')
        with self.assertRaises(ValueError):
            select_configurations('unknown')


if __name__ == '__main__':
    unittest.main()
