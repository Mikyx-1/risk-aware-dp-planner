"""Check score meaning, failure handling and reproducible configuration averaging."""
from dataclasses import FrozenInstanceError
import json
from types import SimpleNamespace
import unittest

from comparison_workflow.overall import (
    CRITERIA, METRIC_VERSION, ScoreSettings, geometric_score, score_components, score_configuration,
    shortest_path_steps, summarize_methods,
)


def outcome(*, goal=True, contacts=0, steps=4, seconds=.1):
    return {'physical': {'success': int(goal and contacts == 0),
                         'reached_goal': goal, 'conflicts': contacts},
            'path_steps': steps, 'planning_wall_seconds': seconds}


def record(method, name, score, *, trials=1, label='complete', available=True, settings=None):
    settings = settings or ScoreSettings()
    return {'method': method, 'configuration_id': name, 'overall_score': score,
            'status': 'complete' if available else 'unavailable', 'study_status': 'complete',
            'availability': 'available' if available else 'author_implementation_unavailable',
            'requested_trials': trials, 'completed_trials': trials if available else 0,
            'overall_score_status': label, 'metric_version': settings.metric_version,
            'score_weights_json': settings.weights_json,
            'planning_budget_seconds': settings.planning_budget_seconds}


class ScoreSettingsTests(unittest.TestCase):
    def test_default_policy_and_copy_are_immutable_and_serializable(self):
        weights = dict.fromkeys(CRITERIA, .2)
        settings = ScoreSettings(weights)
        weights['safe_success'] = .9
        self.assertEqual(settings.weights['safe_success'], .2)
        with self.assertRaises(TypeError):
            settings.weights['safe_success'] = .5
        with self.assertRaises(FrozenInstanceError):
            settings.planning_budget_seconds = 2.
        self.assertEqual(json.loads(json.dumps(settings.to_dict())),
                         {'metric_version': METRIC_VERSION, 'weights': dict.fromkeys(CRITERIA, .2),
                          'planning_budget_seconds': .1})
        defaults = ScoreSettings()
        self.assertEqual(dict(defaults.weights), dict(safe_success=.50, completion=.15,
            collision_avoidance=.25, path_efficiency=.09, planning_efficiency=.01))
        self.assertEqual(ScoreSettings.from_config({}).to_dict(), defaults.to_dict())
        self.assertEqual(ScoreSettings.from_config({'score_weights': dict.fromkeys(CRITERIA, .2)}).to_dict(),
                         settings.to_dict())

    def test_invalid_weights_and_budgets_are_rejected(self):
        for value in (0, -1, float('nan'), float('inf')):
            with self.subTest(budget=value), self.assertRaises(ValueError):
                ScoreSettings(planning_budget_seconds=value)
        for weights in ({'safe_success': 1.}, dict.fromkeys(CRITERIA, .1),
                        dict.fromkeys(CRITERIA, float('nan')),
                        dict(zip(CRITERIA, (0., .25, .25, .25, .25)))):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                ScoreSettings(weights)


class ConfigurationScoreTests(unittest.TestCase):
    def test_normalized_reference_case_and_configurable_budget(self):
        result = score_configuration([outcome()], 4)
        self.assertAlmostEqual(result['overall_score'], 100 * .5**.01)
        equal_weights = score_configuration([outcome()], 4, ScoreSettings(dict.fromkeys(CRITERIA, .2)))
        self.assertAlmostEqual(equal_weights['overall_score'], 100 * .5**.2)
        faster_budget = score_configuration([outcome()], 4, ScoreSettings(planning_budget_seconds=1.))
        self.assertGreater(faster_budget['overall_score'], result['overall_score'])
        self.assertEqual(result['planning_efficiency'], .5)

    def test_failed_route_stays_in_denominators_and_not_completed_path_mean(self):
        result = score_configuration([outcome(steps=8), outcome(goal=False, steps=0)], 4)
        self.assertEqual(result['safe_success'], .5)
        self.assertEqual(result['completion'], .5)
        self.assertEqual(result['mean_completed_path_steps'], 8.)
        self.assertEqual(result['path_efficiency'], .5)
        self.assertAlmostEqual(result['overall_score'], 100 * .5**.75)

    def test_collisions_count_on_failed_and_completed_trials(self):
        result = score_configuration([outcome(contacts=2), outcome(goal=False, contacts=4)], 4)
        self.assertEqual(result['collision_avoidance'], .25)
        self.assertEqual(result['overall_score'], 0.)

    def test_no_completion_and_stationary_goal_are_distinct(self):
        failed = score_configuration([outcome(goal=False, steps=0)], 4)
        self.assertEqual(failed['overall_score'], 0.)
        self.assertEqual(failed['path_efficiency'], 0.)
        self.assertIsNone(failed['mean_completed_path_steps'])
        done = score_configuration([outcome(steps=0, seconds=0)], 0)
        self.assertEqual(done['path_efficiency'], 1.)
        self.assertEqual(done['overall_score'], 100.)

    def test_invalid_raw_measurements_cannot_produce_scores(self):
        invalid = [outcome(contacts=-1), outcome(seconds=float('nan')), outcome(steps=3),
                   outcome(steps=4.5)]
        inconsistent = outcome(contacts=1)
        inconsistent['physical']['success'] = 1
        invalid.append(inconsistent)
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                score_configuration([value], 4)
        with self.assertRaises(ValueError):
            score_configuration([], 4)
        with self.assertRaises(ValueError):
            score_configuration([outcome(steps=3), outcome(steps=8)], 4)
        with self.assertRaises(ValueError):
            geometric_score(dict.fromkeys(CRITERIA, 1.1))

    def test_exported_components_use_the_same_normalization(self):
        raw = score_configuration([outcome(steps=8), outcome(goal=False, steps=0)], 4)
        aggregate = score_components(safe_success=.5, completion=.5, mean_physical_events=0,
                                    mean_completed_path_steps=8, shortest_path_steps=4,
                                    mean_planning_time_s=.1)
        self.assertEqual(raw, aggregate)
        with self.assertRaises(ValueError):
            score_components(safe_success=.5, completion=.25, mean_physical_events=0,
                             mean_completed_path_steps=8, shortest_path_steps=4,
                             mean_planning_time_s=.1)

    def test_obstacle_aware_shortest_path_and_disconnected_goal(self):
        allowed = {(x, y) for x in range(3) for y in range(3)} - {(1, 0), (1, 1)}
        problem = SimpleNamespace(start=(0, 0), goal=(2, 0), allowed_states=allowed)
        self.assertEqual(shortest_path_steps(problem), 6)
        problem.allowed_states = allowed - {(1, 2)}
        with self.assertRaisesRegex(ValueError, 'unreachable'):
            shortest_path_steps(problem)


class MethodSummaryTests(unittest.TestCase):
    def test_equal_configuration_average_is_not_trial_weighted(self):
        rows = [record('old', 'easy', 100., trials=100), record('old', 'hard', 0., trials=1),
                record('new', 'easy', 60., trials=100), record('new', 'hard', 60., trials=1)]
        summary = summarize_methods(rows)
        self.assertEqual([(row['method'], row['overall_score']) for row in summary],
                         [('new', 60.), ('old', 50.)])
        self.assertEqual(summary[0]['scored_configurations'], 2)

    def test_unavailable_incomplete_geometry_and_timing_labels_survive(self):
        rows = [record('fresh', 'one', 80.),
                record('parallel', 'one', 90., label='parallel_diagnostic'),
                record('missing', 'one', None, label='geometry_unavailable'),
                record('partial', 'one', 99.), record('DQN', 'one', None, available=False)]
        rows[-2]['status'] = 'incomplete'
        summary = {row['method']: row for row in summarize_methods(rows)}
        self.assertEqual(summary['parallel']['overall_score_status'], 'parallel_diagnostic')
        self.assertEqual(summary['parallel']['rank'], 1)
        for method in ('missing', 'partial', 'DQN'):
            self.assertIsNone(summary[method]['overall_score'])
            self.assertIsNone(summary[method]['rank'])
        self.assertEqual(summary['missing']['overall_score_status'], 'geometry_unavailable')
        self.assertEqual(summary['partial']['overall_score_status'], 'incomplete')
        self.assertEqual(summary['DQN']['overall_score_status'], 'unavailable')

    def test_missing_configs_duplicates_and_mixed_policies_are_rejected(self):
        one = record('A', 'one', 80.)
        two = record('B', 'one', 70.)
        cases = [[one, dict(one)], [one, record('B', 'two', 70.)],
                 [one, record('B', 'one', 70., settings=ScoreSettings(planning_budget_seconds=.2))]]
        changed = dict(two, metric_version='future-version')
        cases.append([one, changed])
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize_methods(rows)

    def test_csv_strings_keep_the_same_policy_and_score(self):
        row = record('A', 'one', 80.)
        strings = {key: '' if value is None else str(value) for key, value in row.items()}
        self.assertEqual(summarize_methods([row]), summarize_methods([strings]))

    def test_unavailable_method_may_cover_only_part_of_the_suite(self):
        summary = summarize_methods([record('A', 'one', 80.), record('A', 'two', 60.),
                                     record('DQN', 'one', None, available=False)])
        self.assertEqual(summary[0]['overall_score'], 70.)
        self.assertIsNone(summary[1]['overall_score'])
        self.assertEqual(summary[1]['overall_score_status'], 'unavailable')


if __name__ == '__main__':
    unittest.main()
