"""Fast synthetic contracts for custom planners and fair shared execution."""
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from comparison_workflow.core import (
    Problem, call_planner, derived_seed, load_planner, normalize_result,
    validate_path,
)
from comparison_workflow.paper_baselines import baseline_availability
from comparison_workflow.engine import METHODS, coverage, run_study

ROOT = Path(__file__).resolve().parents[2]
from comparison_workflow._support.execution_tapes import ExecutionTape, score_path


DIRECT = [(0, 0), (1, 0), (2, 0)]
AROUND = [(0, 0), (0, 1), (1, 1), (2, 1), (2, 0)]


def small_problem():
    return Problem(shape=(2, 3), obstacles=frozenset(), start=(0, 0), goal=(2, 0),
                   human_starts=((1, 0),), human_goals=((1, 0),),
                   horizon=4, scenarios=2, episodes=3)


def forecasts(problem):
    result = np.empty((problem.scenarios, len(problem.human_starts), problem.horizon+1, 2), np.int32)
    result[...] = (1, 0)
    return result


def seeded_states():
    random.seed(1749)
    random.gauss(0., 1.)  # Preserve a nonempty Python Gaussian cache.
    np.random.seed(2759)
    np.random.normal()  # Preserve NumPy's cached Gaussian state too.
    return random.getstate(), np.random.get_state()


class WorkflowTestCase(unittest.TestCase):
    def setUp(self):
        self.problem = small_problem()
        self.forecasts = forecasts(self.problem)
        self.py_state, self.numpy_state = random.getstate(), np.random.get_state()

    def tearDown(self):
        random.setstate(self.py_state)
        np.random.set_state(self.numpy_state)

    def assert_rng_unchanged(self, state):
        py, numpy = state
        self.assertEqual(py, random.getstate())
        now = np.random.get_state()
        self.assertEqual(numpy[0], now[0])
        np.testing.assert_array_equal(numpy[1], now[1])
        self.assertEqual(numpy[2:], now[2:])


class PlannerContractTests(WorkflowTestCase):
    def test_builtin_dp_and_custom_planner_do_not_share_a_hardcoded_route(self):
        builtin = call_planner(load_planner('dp'), self.problem, self.forecasts, 41)
        custom = call_planner(lambda *args: DIRECT, self.problem, self.forecasts, 41)
        self.assertEqual(builtin['path'], AROUND)
        self.assertEqual(custom['path'], DIRECT)
        self.assertNotEqual(builtin['path'], custom['path'])

    def test_custom_planner_route_is_used_even_when_a_different_route_is_safer(self):
        calls = []

        def custom(problem, supplied, rng):
            calls.append((problem, supplied.shape))
            return {'path': np.asarray(DIRECT, np.int64)}

        result = call_planner(custom, self.problem, self.forecasts, 41)
        self.assertEqual(result['path'], DIRECT)
        self.assertEqual(result['status'], 'planned')
        self.assertTrue(result['reached_goal'])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], (2, 1, 5, 2))
        positions = self.forecasts[0].transpose(1, 0, 2)
        tape = ExecutionTape(positions, np.zeros((5, 1), np.int32), (0,))
        self.assertEqual(score_path(result['path'], tape, self.problem.goal)
                         ['corrected_unique_human_steps']['conflicts'], 1)
        self.assertEqual(score_path(AROUND, tape, self.problem.goal)
                         ['corrected_unique_human_steps']['conflicts'], 0)
        self.assertGreaterEqual(result['selection_wall_seconds'], 0.)
        self.assertGreaterEqual(result['selection_cpu_seconds'], 0.)

    def test_plugin_gets_a_readonly_copy_without_execution_inputs(self):
        original = self.forecasts.copy()

        def custom(problem, supplied, rng):
            self.assertFalse(supplied.flags.writeable)
            self.assertFalse(np.shares_memory(supplied, self.forecasts))
            self.assertFalse(hasattr(problem, 'execution_tape'))
            self.assertFalse(hasattr(problem, 'simulator'))
            with self.assertRaises(ValueError):
                supplied[0, 0, 0] = (0, 0)
            # Even a plugin deliberately re-enabling writes can alter only its
            # own copy; the other methods' shared forecasts remain intact.
            try:
                supplied.setflags(write=True)
            except ValueError:
                pass
            else:
                supplied[...] = (0, 0)
            return AROUND

        call_planner(custom, self.problem, self.forecasts, 42)
        np.testing.assert_array_equal(self.forecasts, original)
        self.assertTrue(self.forecasts.flags.writeable)

    def test_forecastless_plugin_receives_none_and_can_run_normally(self):
        def custom(problem, supplied, rng):
            self.assertIsNone(supplied)
            return DIRECT

        custom.uses_forecasts = False
        result = call_planner(custom, self.problem, None, 85)
        self.assertEqual(result['path'], DIRECT)
        self.assertEqual(result['status'], 'planned')

    def test_python_numpy_and_private_rng_are_reproducible_and_restored(self):
        saved = seeded_states()
        traces = []

        def custom(problem, supplied, rng):
            traces.append((random.random(), random.gauss(0., 1.),
                           float(np.random.random()), float(np.random.normal()), rng.random()))
            return DIRECT

        call_planner(custom, self.problem, self.forecasts, 819)
        self.assert_rng_unchanged(saved)
        call_planner(custom, self.problem, self.forecasts, 819)
        self.assert_rng_unchanged(saved)
        self.assertEqual(traces[0], traces[1])
        self.assertEqual(traces[0][0], random.Random(819).random())
        self.assertEqual(traces[0][-1], random.Random(819).random())

    def test_rng_is_restored_on_planner_exception_and_validation_error(self):
        saved = seeded_states()

        def exploding(problem, supplied, rng):
            random.seed(2)
            np.random.seed(3)
            raise RuntimeError('synthetic planner failure')

        with self.assertRaisesRegex(RuntimeError, 'synthetic planner failure'):
            call_planner(exploding, self.problem, self.forecasts, 47)
        self.assert_rng_unchanged(saved)
        with self.assertRaises(ValueError):
            call_planner(lambda *args: [(0, 0), (1, 1), (2, 0)],
                         self.problem, self.forecasts, 47)
        self.assert_rng_unchanged(saved)

    def test_no_path_and_task_failures_are_explicit_not_silently_dropped(self):
        no_path = call_planner(lambda *args: None, self.problem, self.forecasts, 1)
        self.assertEqual(no_path['status'], 'no_path')
        self.assertEqual(no_path['path'], [(0, 0)])
        self.assertFalse(no_path['reached_goal'])
        incomplete = normalize_result([(0, 0), (1, 0)], self.problem)
        self.assertEqual(incomplete['status'], 'incomplete_path')
        self.assertFalse(incomplete['reached_goal'])
        too_long = AROUND[:3]+[(1, 0), (1, 1), (2, 1), (2, 0)]
        over = normalize_result(too_long, self.problem)
        self.assertEqual(over['status'], 'over_budget')
        self.assertEqual(over['planned_steps'], 6)
        self.assertEqual(len(over['path']), self.problem.horizon+1)
        self.assertFalse(over['reached_goal'])

    def test_problem_attributes_are_frozen_and_allowed_cells_respect_obstacles(self):
        with self.assertRaises(FrozenInstanceError):
            self.problem.goal = (0, 0)
        p = replace(self.problem, obstacles=frozenset({(1, 0)}))
        self.assertEqual(len(p.allowed_states), 5)
        self.assertNotIn((1, 0), p.allowed_states)

    def test_strict_path_validator_rejects_geometry_types_budget_and_goal_errors(self):
        bad = {
            'empty': [], 'missing': None, 'string': '0,0;2,0',
            'wrong start': [(1, 0), (2, 0)], 'wrong goal': [(0, 0), (1, 0)],
            'diagonal': [(0, 0), (1, 1), (2, 0)],
            'waiting': [(0, 0), (0, 0), (1, 0), (2, 0)],
            'out of bounds': [(0, 0), (0, -1), (1, -1), (2, -1), (2, 0)],
            'fractional': [(0, 0), (1.5, 0), (2, 0)],
            'boolean': [(False, 0), (1, 0), (2, 0)],
            'ragged': [(0, 0), (1,), (2, 0)],
            'goal is terminal': DIRECT+[(2, 1), (2, 0)],
            'over deadline': AROUND[:3]+[(1, 0), (1, 1), (2, 1), (2, 0)],
        }
        for name, path in bad.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_path(path, self.problem)
        with self.assertRaises(ValueError):
            validate_path(DIRECT, replace(self.problem, obstacles=frozenset({(1, 0)})))
        self.assertEqual(validate_path(np.asarray(AROUND, np.int64), self.problem), AROUND)

    def test_result_dictionary_must_include_path(self):
        with self.assertRaisesRegex(ValueError, 'contain path'):
            call_planner(lambda *args: {'score': 2}, self.problem, self.forecasts, 1)

    def test_k_dimensions_include_ten_humans(self):
        for k in (2, 4, 6, 8, 10):
            p = replace(self.problem, human_starts=((1, 0),)*k, human_goals=((1, 0),)*k)

            def custom(problem, supplied, rng):
                self.assertEqual(len(problem.human_starts), k)
                self.assertEqual(supplied.shape, (2, k, 5, 2))
                return AROUND

            self.assertEqual(call_planner(custom, p, forecasts(p), k)['path'], AROUND)


class PluginLoadingTests(WorkflowTestCase):
    def make_file(self, directory, name, content):
        path = Path(directory)/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_file_plugin_import_restores_rng_and_runs_its_entrypoint(self):
        saved = seeded_states()
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_file(directory, 'new algorithm.py',
                'import random\nimport numpy as np\nrandom.random()\nnp.random.random()\n'
                'def plan(problem, forecasts, rng):\n    return [(0,0),(1,0),(2,0)]\n')
            planner = load_planner(f'{path}:plan')
            self.assert_rng_unchanged(saved)
            self.assertEqual(call_planner(planner, self.problem, self.forecasts, 4)['path'], DIRECT)

    def test_failed_import_restores_rng(self):
        saved = seeded_states()
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_file(directory, 'bad.py',
                'import random\nimport numpy as np\nrandom.seed(9)\nnp.random.seed(10)\n'
                'raise RuntimeError("synthetic import failure")\n')
            with self.assertRaisesRegex(RuntimeError, 'synthetic import failure'):
                load_planner(f'{path}:plan')
            self.assert_rng_unchanged(saved)

    def test_import_errors_missing_entry_and_noncallable_are_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_file(directory, 'bad_entry.py', 'plan=7\n')
            with self.assertRaises(TypeError):
                load_planner(f'{path}:plan')
            with self.assertRaises(AttributeError):
                load_planner(f'{path}:missing')
            with self.assertRaises(FileNotFoundError):
                load_planner(f'{directory}/absent.py:plan')
        with self.assertRaises(ValueError):
            load_planner('module_without_function')

    def test_same_basename_files_do_not_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            a = self.make_file(directory, 'a/algorithm.py',
                               'def plan(*args):\n    return [(0,0),(1,0),(2,0)]\n')
            b = self.make_file(directory, 'b/algorithm.py',
                               'def plan(*args):\n    return [(0,0),(0,1),(1,1),(2,1),(2,0)]\n')
            first, second = load_planner(f'{a}:plan'), load_planner(f'{b}:plan')
            self.assertEqual(call_planner(first, self.problem, self.forecasts, 1)['path'], DIRECT)
            self.assertEqual(call_planner(second, self.problem, self.forecasts, 1)['path'], AROUND)

    def test_seed_names_are_stable_and_separate(self):
        self.assertEqual(derived_seed(7, 'planner'), derived_seed(7, 'planner'))
        self.assertNotEqual(derived_seed(7, 'planner'), derived_seed(7, 'execution'))
        self.assertTrue(0 <= derived_seed(7, 'planner') < 2**32)


class PhysicalScoringTests(unittest.TestCase):
    def test_reordered_humans_do_not_create_a_physical_swap(self):
        # Robot 0,0 -> 1,0. Final list index 0 belongs to a different human;
        # the original index-based swap check fabricates a collision.
        tape = ExecutionTape(np.asarray([[[1, 0], [2, 0]], [[2, 0], [0, 0]]], np.int32),
                             np.asarray([[0, 1], [1, 0]], np.int32), (5, 9))
        scored = score_path([(0, 0), (1, 0)], tape, (1, 0))
        self.assertEqual(scored['source']['conflicts'], 1)
        self.assertEqual(scored['corrected_unique_human_steps']['conflicts'], 0)
        self.assertEqual(scored['source']['success'], 0)
        self.assertEqual(scored['corrected_unique_human_steps']['success'], 1)


class BaselineCoverageTests(unittest.TestCase):
    def test_missing_author_sources_are_explicitly_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            result = baseline_availability(directory)
        self.assertTrue({'astar', 'mdp', 'rrt', 'mprl'} <= set(result))
        for name in ('astar', 'mdp', 'rrt'):
            with self.subTest(method=name):
                self.assertFalse(result[name]['available'])
                self.assertEqual(result[name]['status'], 'missing_or_unverified_source')
                self.assertTrue(result[name]['reason'])

    def test_modified_author_source_is_not_treated_as_authentic(self):
        with tempfile.TemporaryDirectory() as directory:
            for snapshot in ('c5e974d4', '3bd5a073'):
                path = Path(directory)/snapshot/'environment.py'
                path.parent.mkdir()
                path.write_text('class Env:\n    pass\n')
            result = baseline_availability(directory)
        for name in ('astar', 'mdp', 'rrt'):
            with self.subTest(method=name):
                self.assertFalse(result[name]['available'])
                self.assertIn('hash differs', result[name]['reason'])


def fake_trial(k, seed, config, output):
    outcome = {'conflicts': 0, 'success': 1, 'reached_goal': True}
    results = {name: {'status': 'planned', 'planned_steps': 2, 'path_steps': 2,
        'reached_goal': True, 'source': dict(outcome), 'physical': dict(outcome),
        'planning_wall_seconds': .01, 'planning_cpu_seconds': .009} for name in METHODS}
    return {'humans': k, 'seed': seed, 'results': results,
            'paths': {name: DIRECT for name in METHODS},
            'all_paths_selected_before_execution': True, 'source_evaluator_exact': True}


class StudyLifecycleTests(unittest.TestCase):
    @staticmethod
    def config(**kwargs):
        result = dict(algorithm='dp', humans=[2], rounds=1, workers=1,
            scenarios=2, episodes=1, candidates=2, horizon=4, seed=31)
        result.update(kwargs)
        return result

    @staticmethod
    def available():
        return {name: {'available': True, 'status': 'synthetic_test_provider'}
                for name in METHODS if name != 'candidate'}

    def test_complete_study_freezes_disjoint_seed_ranges_and_all_five_methods(self):
        calls = []

        def trial(k, seed, config, output):
            calls.append((k, seed))
            return fake_trial(k, seed, config, output)

        config = self.config()
        config.update(humans=[2, 4, 10], rounds=2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'study'
            summary = run_study(config, output, trial_runner=trial, availability=self.available())
            manifest = json.loads((output/'manifest.json').read_text())
            rows = [json.loads(line) for line in (output/'trials.jsonl').read_text().splitlines()]
            self.assertTrue(summary['complete'])
            self.assertEqual(summary['trials'], 6)
            self.assertEqual(manifest['status'], 'complete')
            self.assertTrue(manifest['coverage_complete'])
            self.assertEqual(set(summary['methods']), set(METHODS))
            self.assertEqual(calls, [(2, 31), (2, 32), (4, 33), (4, 34), (10, 35), (10, 36)])
            self.assertEqual([(r['humans'], r['seed']) for r in rows], calls)
            for name in ('summary.json', 'results.csv', 'report.md'):
                self.assertTrue((output/name).is_file())

    def test_legitimate_no_path_remains_in_denominators(self):
        def trial(k, seed, config, output):
            row = fake_trial(k, seed, config, output)
            row['results']['rrt'].update(status='no_path', planned_steps=0, path_steps=0,
                reached_goal=False, source={'conflicts': 0, 'success': 0, 'reached_goal': False},
                physical={'conflicts': 0, 'success': 0, 'reached_goal': False})
            row['paths']['rrt'] = [(0, 0)]
            return row

        with tempfile.TemporaryDirectory() as directory:
            summary = run_study(self.config(), Path(directory)/'study',
                trial_runner=trial, availability=self.available())
            result = summary['counts']['2']['methods']['rrt']['physical']
            self.assertTrue(summary['complete'])
            self.assertEqual(result['trials'], 1)
            self.assertEqual(result['goal_completion_rate'], 0.)
            self.assertEqual(result['collision_free_goal_success'], 0.)
            self.assertEqual(result['failure_counts']['no_path'], 1)
            self.assertIsNone(result['mean_conflicts_goal_completed_only'])

    def test_trial_exception_leaves_failed_manifest_and_incomplete_reports(self):
        def trial(*args):
            raise RuntimeError('synthetic trial failure')

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'study'
            with self.assertRaisesRegex(RuntimeError, 'synthetic trial failure'):
                run_study(self.config(), output, trial_runner=trial, availability=self.available())
            manifest = json.loads((output/'manifest.json').read_text())
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(manifest['status'], 'failed')
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['trials'], 0)
            self.assertEqual(summary['expected_trials'], 1)
            self.assertIn('synthetic trial failure', manifest['run_error'])

    def test_error_outcome_is_saved_and_never_counted_as_complete(self):
        def trial(k, seed, config, output):
            return {'humans': k, 'seed': seed, 'error': 'synthetic returned error'}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'study'
            with self.assertRaisesRegex(RuntimeError, 'synthetic returned error'):
                run_study(self.config(), output, trial_runner=trial, availability=self.available())
            rows = [json.loads(line) for line in (output/'trials.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['seed'], 31)
            self.assertFalse(json.loads((output/'summary.json').read_text())['complete'])
            self.assertEqual(json.loads((output/'manifest.json').read_text())['status'], 'failed')

    def test_missing_method_or_bad_plugin_fails_before_any_trial(self):
        def forbidden(*args):
            self.fail('A trial ran despite failed preflight')

        with tempfile.TemporaryDirectory() as directory:
            missing = self.available()
            missing['mdp'] = {'available': False, 'reason': 'synthetic missing source'}
            output = Path(directory)/'missing'
            with self.assertRaisesRegex(ValueError, 'mdp'):
                run_study(self.config(), output, trial_runner=forbidden, availability=missing)
            self.assertFalse(output.exists())
            config = self.config()
            config['algorithm'] = str(Path(directory)/'absent.py')+':plan'
            output = Path(directory)/'bad_plugin'
            with self.assertRaises(FileNotFoundError):
                run_study(config, output, trial_runner=forbidden, availability=self.available())
            self.assertFalse(output.exists())

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'study'
            run_study(self.config(), output, trial_runner=fake_trial, availability=self.available())
            original = (output/'manifest.json').read_bytes()
            with self.assertRaises(FileExistsError):
                run_study(self.config(), output, trial_runner=fake_trial, availability=self.available())
            self.assertEqual((output/'manifest.json').read_bytes(), original)

    def test_wrong_seed_record_cannot_mark_the_declared_study_complete(self):
        def trial(k, seed, config, output):
            return fake_trial(k, seed+9000, config, output)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'study'
            with self.assertRaises((ValueError, RuntimeError)):
                run_study(self.config(), output, trial_runner=trial, availability=self.available())
            self.assertEqual(json.loads((output/'manifest.json').read_text())['status'], 'failed')
            self.assertFalse(json.loads((output/'summary.json').read_text())['complete'])

    def test_full_record_count_with_duplicate_seed_is_still_incomplete(self):
        def trial(k, seed, config, output):
            return fake_trial(k, config['seed'], config, output)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'study'
            with self.assertRaises((ValueError, RuntimeError)):
                run_study(self.config(rounds=2), output, trial_runner=trial, availability=self.available())
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['trials'], 2)
            self.assertEqual(summary['expected_trials'], 2)
            self.assertFalse(summary['complete'])
            self.assertEqual(json.loads((output/'manifest.json').read_text())['status'], 'failed')

    def test_invalid_outcome_metrics_cannot_leave_a_complete_report(self):
        def trial(k, seed, config, output):
            row = fake_trial(k, seed, config, output)
            row['results']['candidate']['physical']['reached_goal'] = False
            return row

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'study'
            with self.assertRaises(ValueError):
                run_study(self.config(), output, trial_runner=trial, availability=self.available())
            self.assertEqual(json.loads((output/'manifest.json').read_text())['status'], 'failed')
            self.assertFalse(json.loads((output/'summary.json').read_text())['complete'])


class ActualCliSmokeTests(unittest.TestCase):
    def test_cli_keeps_scores_settings_and_configuration_quality(self):
        if not shutil.which('g++') or not all(v['available'] for v in coverage().values()):
            self.skipTest('Compiler or pinned paper sources unavailable')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            output = directory / 'smoke.csv'
            command = [sys.executable, str(ROOT / 'compare.py'), '--smoke',
                       '--no-cache', '--output', str(output)]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                                       text=True, timeout=60)
            self.assertEqual(completed.returncode, 0, completed.stdout + '\n' + completed.stderr)
            self.assertEqual(set(directory.iterdir()),
                             {output, directory/'smoke_overall.csv', directory/'smoke_metric.json'})
            with output.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 5)
            self.assertEqual({row['method'] for row in rows}, {'DP', 'A*', 'MDP', 'RRT*', 'MPRL (repaired)'})
            for row in rows:
                self.assertEqual((row['K'], row['map_rows'], row['map_cols'], row['horizon']),
                                 ('2', '3', '4', '8'))
                self.assertEqual((row['requested_trials'], row['completed_trials']), ('1', '1'))
                self.assertEqual(row['status'], 'complete')
                self.assertEqual(row['synthetic_smoke'], 'True')
                self.assertEqual(row['timing_mode'], 'sequential')
                self.assertEqual(row['timing_source'], 'fresh')
                self.assertGreaterEqual(float(row['mean_planning_time_s']), 0.)
                self.assertGreaterEqual(float(row['mean_physical_events']), 0.)
                self.assertIn(float(row['physical_success_pct']), (0., 100.))

    def test_custom_plugin_and_forecastless_rng_replay_the_same_execution(self):
        if not shutil.which('g++'):
            self.skipTest('Native compiler is unavailable')
        available = coverage()
        if not all(v['available'] for v in available.values()):
            self.skipTest('Pinned paper sources are unavailable; core and lifecycle tests remain independent')
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            plugin = directory/'custom.py'
            path = [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 0)]
            plugin.write_text('def plan(problem, forecasts, rng):\n'
                f'    return {{"path": {path!r}}}\n')
            output = directory/'smoke'
            config = dict(algorithm=f'{plugin}:plan', humans=[2], rounds=1, workers=1,
                scenarios=16, episodes=30, candidates=16, horizon=8, seed=20261105,
                smoke=True, baseline_cache=None)
            run_study(config, output)
            summary = json.loads((output/'summary.json').read_text())
            manifest = json.loads((output/'manifest.json').read_text())
            row = json.loads((output/'trials.jsonl').read_text().splitlines()[0])
            self.assertTrue(summary['complete'])
            self.assertTrue(summary['smoke_only'])
            self.assertFalse(summary['performance_evidence'])
            self.assertEqual(manifest['status'], 'complete')
            self.assertIsNone(manifest['config']['baseline_cache'])
            self.assertFalse(row['cache_hit'])
            self.assertEqual(set(row['results']), set(METHODS))
            self.assertEqual(row['paths']['candidate'], [list(p) for p in path])
            self.assertEqual(row['actual_forecast_shape'], [16, 2, 9, 2])
            self.assertTrue(row['all_paths_selected_before_execution'])
            self.assertTrue(row['source_evaluator_exact'])
            with np.load(output/row['tape'], allow_pickle=False) as cached:
                positions = cached['positions_by_id']
                order = cached['order']
            for method in METHODS:
                route = row['paths'][method]
                physical = source = 0
                for t, (u, v) in enumerate(zip(route, route[1:])):
                    for human in range(positions.shape[1]):
                        old, new = tuple(positions[t, human]), tuple(positions[t+1, human])
                        physical += int(new == tuple(v) or (old == tuple(v) and new == tuple(u)))
                        old_list = tuple(positions[t, order[t, human]])
                        new_list = tuple(positions[t+1, order[t+1, human]])
                        source += int(new_list == tuple(v))
                        source += int(new_list == tuple(u) and old_list == tuple(v))
                self.assertEqual(row['results'][method]['physical']['conflicts'], physical)
                self.assertEqual(row['results'][method]['source']['conflicts'], source)
                self.assertEqual(row['results'][method]['physical']['success'],
                    int(physical == 0 and route[-1] == [3, 0]))
            text = (output/'report.md').read_text()
            self.assertIn('component sums', text)
            self.assertIn('Synthetic wiring smoke', text)
            self.assertIn('not paper performance evidence', text)
            # A forecastless stochastic plugin must not inherit or perturb
            # the private execution RNG, and must not be charged shared MC.
            second_plugin = directory/'randomized_no_forecasts.py'
            second_plugin.write_text('import random\nimport numpy as np\n'
                'def plan(problem, forecasts, rng):\n'
                '    assert forecasts is None\n'
                '    random.gauss(0,1)\n    np.random.normal()\n    np.random.seed(991)\n'
                f'    return {{"path": {path!r}}}\n'
                'plan.uses_forecasts = False\n')
            second_output = directory/'smoke_no_forecasts'
            run_study({**config, 'algorithm': f'{second_plugin}:plan'}, second_output)
            second_row = json.loads((second_output/'trials.jsonl').read_text().splitlines()[0])
            self.assertFalse(second_row['cache_hit'])
            self.assertEqual(row['forecast_sha256'], second_row['forecast_sha256'])
            self.assertEqual(row['paths'], second_row['paths'])
            self.assertEqual(second_row['results']['candidate']['shared_forecast_wall_seconds'], 0.)
            for method in METHODS:
                self.assertEqual(row['results'][method]['source'], second_row['results'][method]['source'])
                self.assertEqual(row['results'][method]['physical'], second_row['results'][method]['physical'])
            with np.load(second_output/second_row['tape'], allow_pickle=False) as cached:
                np.testing.assert_array_equal(positions, cached['positions_by_id'])
                np.testing.assert_array_equal(order, cached['order'])

    def test_real_spawn_workers_complete_two_synthetic_trials(self):
        if not shutil.which('g++') or not all(v['available'] for v in coverage().values()):
            self.skipTest('Compiler or pinned paper sources unavailable')
        config = dict(algorithm='dp', humans=[2], rounds=2, workers=2, scenarios=16,
            episodes=30, candidates=16, horizon=8, seed=20261105, smoke=True,
            baseline_cache=None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'parallel_smoke'
            summary = run_study(config, output)
            rows = [json.loads(line) for line in (output/'trials.jsonl').read_text().splitlines()]
            self.assertTrue(summary['complete'])
            self.assertTrue(summary['smoke_only'])
            self.assertFalse(summary['performance_evidence'])
            self.assertTrue(summary['timing_is_parallel_diagnostic'])
            self.assertEqual(sorted((r['humans'], r['seed']) for r in rows),
                             [(2, 20261105), (2, 20261106)])
            for row in rows:
                self.assertEqual(set(row['results']), set(METHODS))
                self.assertEqual(row['actual_forecast_shape'], [16, 2, 9, 2])
                self.assertFalse(row['cache_hit'])
                self.assertTrue(row['all_paths_selected_before_execution'])
                self.assertTrue((output/row['tape']).is_file())


if __name__ == '__main__':
    unittest.main()
