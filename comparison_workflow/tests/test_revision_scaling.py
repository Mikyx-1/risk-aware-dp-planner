"""Geometry/density/protocol checks for the larger exact-solver study."""
import unittest

from comparison_workflow.revision_scaling import FAMILIES, make_problem, measure


class ScalingTests(unittest.TestCase):
    def test_independent_geometry_and_area_scaled_crowds(self):
        for family in FAMILIES:
            small, first = make_problem(family, 24, 2, 4)
            large, second = make_problem(family, 48, 8, 4)
            self.assertEqual(small.horizon, first['shortest_distance'] + 2)
            self.assertEqual(large.horizon, second['shortest_distance'] + 8)
            self.assertNotEqual(first['geometry_sha256'], second['geometry_sha256'])
            self.assertEqual(first['humans'], max(2, round(.01 * first['traversable_area'])))
            self.assertGreater(second['humans'], first['humans'])
            self.assertTrue(all(s != g for s, g in zip(large.human_starts, large.human_goals)))
            again, metadata = make_problem(family, 24, 2, 4)
            self.assertEqual(small, again)
            self.assertEqual(first, metadata)

    def test_solver_objectives_and_identical_reset_forecasts(self):
        spec = dict(family='random', side=8, slack=4, scenarios=4)
        dp, graph = (measure(spec, method) for method in ('dp', 'dijkstra'))
        self.assertEqual(dp['forecast_sha256'], graph['forecast_sha256'])
        self.assertEqual((dp['forecast_total_conflicts'], dp['steps']),
                         (graph['forecast_total_conflicts'], graph['steps']))
        for record in (dp, graph):
            self.assertGreaterEqual(record['peak_process_rss_mib'], record['baseline_peak_rss_mib'])
            self.assertAlmostEqual(record['pipeline_seconds'],
                                   record['forecast_seconds'] + record['selection_seconds'], places=3)


if __name__ == '__main__':
    unittest.main()
