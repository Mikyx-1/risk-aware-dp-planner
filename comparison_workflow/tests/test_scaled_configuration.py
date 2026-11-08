"""Scaled extensions preserve source geometry provenance and valid missions."""
from collections import deque
import json
from pathlib import Path
import subprocess
import sys
import unittest

from comparison_workflow.configurations import (
    configuration_details, configuration_source, resolve_configuration,
    select_configurations,
)
from comparison_workflow.overall import shortest_path_steps


class ScaledConfigurationTests(unittest.TestCase):
    def test_selection_and_cli_keep_published_and_default_suites_unchanged(self):
        self.assertEqual(select_configurations('scaled'), ['scaled_50x50_k10'])
        self.assertEqual(select_configurations('scaled', [10], map_sizes=[50]),
                         ['scaled_50x50_k10'])
        self.assertEqual(select_configurations('scaled', [10], map_sizes=[100]),
                         ['scaled_100x100_k10'])
        self.assertEqual(select_configurations('scaled', [10, 2], map_sizes=[100, 50]),
                         ['scaled_100x100_k10', 'scaled_100x100_k2',
                          'scaled_50x50_k10', 'scaled_50x50_k2'])
        self.assertEqual(len(select_configurations('grid')), 18)
        self.assertEqual(len(select_configurations('paper')), 8)
        for options in ({'map_sizes': [40]}, {'map_sizes': [True]}, {'map_sizes': [50.]},
                        {'map_sizes': []}, {'map_sizes': [100, 100]},
                        {'layout_seeds': [7]}, {'humans': [0]},
                        {'humans': [10, 10]}, {'humans': [True]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                select_configurations('scaled', **options)
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, str(root/'compare.py'), '--suite',
            'scaled', '--maps', '50', '--humans', '10', '--list-configs'], cwd=root,
            text=True, capture_output=True, check=True)
        record = json.loads(result.stdout)['configurations'][0]
        self.assertEqual((record['shape'], record['humans'], record['horizon']),
                         ([50, 50], 10, 100))
        self.assertFalse(record['paper_configuration'])

    def test_geometry_endpoints_and_all_human_pairs_are_reachable(self):
        old = resolve_configuration('table5_40x40_k10')
        new = resolve_configuration('scaled_50x50_k10')
        self.assertEqual(new, resolve_configuration('scaled_50x50_k10'))
        self.assertEqual((new.shape, new.start, new.goal, new.horizon),
                         ((50, 50), (0, 0), (49, 49), 100))
        self.assertEqual(shortest_path_steps(new), 98)
        forward = lambda p: tuple((2*v*49+39)//78 for v in p)
        self.assertEqual(new.human_starts, tuple(map(forward, old.human_starts)))
        self.assertEqual(new.human_goals, tuple(map(forward, old.human_goals)))
        self.assertTrue(set(new.human_starts+new.human_goals).issubset(new.allowed_states))
        allowed = new.allowed_states
        reached, queue = {new.start}, deque([new.start])
        while queue:
            x, y = queue.popleft()
            for p in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
                if p in allowed and p not in reached:
                    reached.add(p); queue.append(p)
        self.assertTrue(set(new.human_starts+new.human_goals+(new.goal,)).issubset(reached))
        inverse = lambda v: (2*v*39+49)//98
        expected = {(x,y) for y in range(50) for x in range(50)
                    if (inverse(x),inverse(y)) in old.obstacles}
        self.assertEqual(new.obstacles, expected)

    def test_source_pin_and_overrides_are_preserved(self):
        old = configuration_source('table5_40x40_k10')
        new = configuration_source('scaled_50x50_k10')
        self.assertEqual(new['local_path'], old['local_path'])
        self.assertEqual(new['sha256'], old['sha256'])
        self.assertTrue(new['generated'])
        details = configuration_details('scaled_50x50_k10')
        self.assertEqual(details['benchmark_suite'], 'scaled')
        self.assertEqual(details['human_layout'], 'scaled_manuscript_first_k')
        self.assertIsNone(details['paper_table'])
        self.assertIn('dqn', details['comparison_methods'])
        overridden = resolve_configuration('scaled_50x50_k10',
            {'horizon_override': 102, 'scenarios': 17, 'episodes': 29})
        self.assertEqual((overridden.horizon, overridden.scenarios, overridden.episodes),
                         (102, 17, 29))

    def test_100_square_scales_directly_from_40_with_reachable_endpoints(self):
        old = resolve_configuration('table5_40x40_k10')
        new = resolve_configuration('scaled_100x100_k10')
        self.assertEqual((new.shape, new.start, new.goal, new.horizon),
                         ((100, 100), (0, 0), (99, 99), 200))
        self.assertEqual(shortest_path_steps(new), 198)
        forward = lambda p: tuple((2*v*99+39)//78 for v in p)
        self.assertEqual(new.human_starts, tuple(map(forward, old.human_starts)))
        self.assertEqual(new.human_goals, tuple(map(forward, old.human_goals)))
        allowed = new.allowed_states
        reached, queue = {new.start}, deque([new.start])
        while queue:
            x, y = queue.popleft()
            for p in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
                if p in allowed and p not in reached:
                    reached.add(p); queue.append(p)
        self.assertTrue(set(new.human_starts+new.human_goals+(new.goal,)).issubset(reached))
        inverse = lambda v: (2*v*39+99)//198
        expected = {(x,y) for y in range(100) for x in range(100)
                    if (inverse(x),inverse(y)) in old.obstacles}
        self.assertEqual(new.obstacles, expected)
        source = configuration_source('scaled_100x100_k10')
        self.assertEqual(source['sha256'], configuration_source('scaled_50x50_k10')['sha256'])
        self.assertEqual(source['generation'], 'nearest_neighbor_endpoint_aligned_40_to_100_v1')
        self.assertEqual(source['generated_shape'], [100, 100])


if __name__ == '__main__':
    unittest.main()
