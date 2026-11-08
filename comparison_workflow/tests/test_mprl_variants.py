"""Variant identity, private world RNGs and honest full planning costs."""
import csv
import json
from pathlib import Path
import random
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from comparison_workflow import engine, reference
from comparison_workflow.core import Problem
from comparison_workflow.csv_runner import run_csv_study


class VariantConfigurationTests(unittest.TestCase):
    def test_invalid_variant_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'study'
            with self.assertRaisesRegex(ValueError, 'variant'):
                engine.run_study({'mprl_variant': 'unknown'}, output)
            self.assertFalse(output.exists())

    def test_variant_and_world_protocol_separate_cache_keys(self):
        problem = Problem((3, 4), frozenset(), (0, 0), (3, 0),
                          ((0, 2),), ((3, 2),), horizon=8, scenarios=2, episodes=1)
        base = SimpleNamespace(implementation_hashes=lambda source: {})
        with tempfile.TemporaryDirectory() as folder, patch.object(engine, 'coverage', return_value={}):
            config = {'baseline_cache': folder, 'candidates': 2, 'mdp_backend': 'python'}
            released = engine._trial_cache(problem, 7, {**config, 'mprl_variant': 'released'}, base)
            repaired = engine._trial_cache(problem, 7, {**config, 'mprl_variant': 'repaired'}, base)
        self.assertNotEqual(released.key, repaired.key)
        self.assertNotEqual(released.problem['world_protocol'], repaired.problem['world_protocol'])


@unittest.skipUnless(shutil.which('g++'), 'Native adapters require g++')
class VariantIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(item['available'] for item in engine.coverage().values()):
            raise unittest.SkipTest('Pinned source cache unavailable')

    def setUp(self):
        py, numpy = random.getstate(), np.random.get_state()
        self.addCleanup(random.setstate, py)
        self.addCleanup(np.random.set_state, numpy)
        self.config = {'algorithm': 'dp', 'humans': [2], 'rounds': 1, 'workers': 1,
            'scenarios': 16, 'episodes': 30, 'candidates': 16, 'horizon': 8,
            'seed': 37, 'smoke': True, 'baseline_cache': None, 'mprl_variant': 'repaired'}

    def trial(self, output, **changes):
        output.mkdir()
        (output/'tapes').mkdir()
        return engine.run_trial(2, 37, {**self.config, **changes}, output)

    def test_direct_reference_default_preserves_released_definitions(self):
        reference.initialize()
        original = reference.SOURCE['MultiPathGenerator']
        problem = engine.make_problem(2, self.config)
        reference.initialize(mprl_variant='repaired', problem=problem, context={})
        self.assertIsNot(reference.SOURCE['MultiPathGenerator'], original)
        self.assertEqual(reference.SOURCE['MultiPathGenerator'].__name__, 'TrialGenerator')
        reference.initialize()
        self.assertEqual(reference.SOURCE['MultiPathGenerator'].__name__, 'MultiPathGenerator')
        fresh = reference.load_definitions()
        self.assertEqual(fresh['MultiPathGenerator'].__name__, 'MultiPathGenerator')

    def test_generation_rng_draws_cannot_change_forecasts_or_execution(self):
        from comparison_workflow import mprl_repaired
        install = mprl_repaired.install

        def with_extra_draws(namespace, problem, context):
            generator = install(namespace, problem, context)
            generate = generator.generate_paths

            def noisy(self):
                for _ in range(113):
                    random.random()
                    np.random.random()
                return generate(self)

            generator.generate_paths = noisy
            return generator

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = self.trial(root/'first')
            with patch.object(mprl_repaired, 'install', side_effect=with_extra_draws):
                second = self.trial(root/'second')
            self.assertEqual(first['forecast_sha256'], second['forecast_sha256'])
            for method in ('candidate', 'astar', 'mdp', 'rrt'):
                self.assertEqual(first['paths'][method], second['paths'][method])
                self.assertEqual(first['results'][method]['physical'], second['results'][method]['physical'])
            with np.load(root/'first'/first['tape']) as a, np.load(root/'second'/second['tape']) as b:
                for name in a.files:
                    np.testing.assert_array_equal(a[name], b[name])
        self.assertTrue(second['all_paths_selected_before_execution'])
        self.assertTrue(second['source_evaluator_exact'])

    def test_no_candidate_is_no_path_and_full_cost_includes_learner_setup(self):
        from comparison_workflow.mprl_repaired import RepairedMultiPathGenerator
        clocks = []
        clock_type = engine.PlanningClock

        def make_clock(**kwargs):
            clock = clock_type(**kwargs)
            clocks.append(clock)
            return clock

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(RepairedMultiPathGenerator, 'generate_paths', return_value={}), \
                patch.object(engine, 'PlanningClock', side_effect=make_clock):
            row = self.trial(Path(folder)/'study')
        result = row['results']['mprl']
        self.assertEqual(result['status'], 'no_path')
        self.assertFalse(result['physical']['success'])
        self.assertTrue(result['provenance']['no_complete_candidate'])
        self.assertNotIn('planning_failure', result['provenance'])
        self.assertTrue(clocks[0].monotonic)
        wall = clocks[0].calls[1][0]-clocks[0].calls[0][0]
        cpu = clocks[0].calls[1][1]-clocks[0].calls[0][1]
        self.assertAlmostEqual(result['planning_wall_seconds'],
            wall+result['provenance']['learner_setup_wall_seconds']
            +result['provenance']['simulator_setup_wall_seconds'])
        self.assertAlmostEqual(result['planning_cpu_seconds'],
            cpu+result['provenance']['learner_setup_cpu_seconds']
            +result['provenance']['simulator_setup_cpu_seconds'])
        self.assertGreaterEqual(result['planning_wall_seconds'], wall)

    def test_csv_and_overall_keep_repaired_label_and_source_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'study.csv'
            result = run_csv_study(self.config, output)
            with output.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            repaired = next(row for row in rows if row['method'] == 'MPRL (repaired)')
            self.assertEqual(repaired['mprl_variant'], 'repaired')
            self.assertEqual(repaired['world_protocol'], 'independent_rng_source_carryover_v1')
            diagnostics = json.loads(repaired['mprl_repair_diagnostics_json'])
            self.assertEqual(diagnostics['candidate_count']['trials'], 1)
            self.assertLessEqual(diagnostics['candidate_count']['max'], self.config['candidates'])
            self.assertIn('legality_rejections', diagnostics)
            with Path(result['overall_csv']).open(newline='') as stream:
                self.assertIn('MPRL (repaired)', {row['method'] for row in csv.DictReader(stream)})
            metadata = json.loads(Path(result['metric_json']).read_text())
        self.assertFalse(metadata['mprl']['source_equivalent'])
        self.assertFalse(metadata['mprl']['numeric_paper_reproduction_claim'])
        self.assertTrue(any(Path(path).name == 'mprl_repaired.py'
                            for path in metadata['source_sha256']))

    def test_no_candidate_count_and_diagnostics_survive_temporary_file_cleanup(self):
        from comparison_workflow.mprl_repaired import RepairedMultiPathGenerator
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(RepairedMultiPathGenerator, 'generate_paths', return_value={}):
            output = Path(folder)/'empty.csv'
            run_csv_study(self.config, output)
            with output.open(newline='') as stream:
                row = next(row for row in csv.DictReader(stream)
                           if row['method'] == 'MPRL (repaired)')
            self.assertEqual(len(list(Path(folder).iterdir())), 3)
        self.assertEqual(row['no_complete_candidate_trials'], '1')
        self.assertEqual(row['planning_failure_trials'], '0')
        self.assertEqual(row['no_path_trials'], '1')
        self.assertEqual(float(row['physical_success_pct']), 0.)
        diagnostics = json.loads(row['mprl_repair_diagnostics_json'])
        self.assertEqual(diagnostics['candidate_count']['sum'], 0.)


if __name__ == '__main__':
    unittest.main()
