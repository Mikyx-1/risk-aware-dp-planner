"""Cache identity, immutable writes and forecast/execution separation."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from comparison_workflow.cache import BASELINES, CacheIntegrityError, TrialCache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.problem = {'shape': (2, 2), 'obstacles': frozenset(),
            'start': (0, 0), 'goal': (1, 0), 'human_starts': ((1, 1),),
            'human_goals': ((0, 1),), 'horizon': 2, 'scenarios': 2,
            'episodes': 3, 'candidates': 4}
        self.identity = {'mprl': {'sha256': 'baseline-a'}, 'mdp': {'sha256': 'baseline-b'}}
        self.cache = TrialCache(self.folder/'cache', self.problem, 7, self.identity)
        self.output = self.folder/'run'
        (self.output/'tapes').mkdir(parents=True)
        tape = self.output/'tapes/future.npz'
        np.savez_compressed(tape,
            positions_by_id=np.array([[[1, 1]], [[0, 1]], [[0, 1]]], np.int32),
            order=np.zeros((3, 1), np.int32), human_ids=np.array([0], np.int32))
        self.forecasts = np.zeros((2, 1, 3, 2), np.int32)
        record = {'status': 'planned', 'planned_steps': 1, 'path_steps': 1,
            'planning_wall_seconds': .1, 'planning_cpu_seconds': .09,
            'physical': {'conflicts': 99}, 'source': {'conflicts': 88}}
        self.row = {'paths': {name: [(0, 0), (1, 0)] for name in BASELINES},
            'results': {name: copy.deepcopy(record) for name in BASELINES},
            'tape': 'tapes/future.npz', 'tape_sha256': hashlib.sha256(tape.read_bytes()).hexdigest(),
            'source_evaluator_exact': True}

    def save(self):
        self.cache.save(self.forecasts, self.row, self.output, .02, .01)

    def test_candidate_and_worker_changes_hit_but_source_or_problem_changes_miss(self):
        changed = dict(self.problem, algorithm='new.py:plan', workers=8, rounds=500)
        other = TrialCache(self.cache.root, changed, 7,
            dict(self.identity, candidate_code='different-code'))
        self.assertEqual(self.cache.key, other.key)
        for field in ('episodes', 'scenarios', 'candidates'):
            with self.subTest(field=field):
                p = dict(self.problem, **{field: self.problem[field]+1})
                self.assertNotEqual(self.cache.key, TrialCache(self.cache.root, p, 7, self.identity).key)
        self.assertNotEqual(self.cache.key,
            TrialCache(self.cache.root, self.problem, 8, self.identity).key)
        self.assertNotEqual(self.cache.key,
            TrialCache(self.cache.root, self.problem, 7, {'mprl': {'sha256': 'changed'}}).key)

    def test_inputs_do_not_read_future_and_contain_no_outcome_scores(self):
        self.save()
        original_read = Path.read_bytes
        original_load = np.load
        def guarded_read(path):
            if path.name == 'tape.npz':
                raise AssertionError('Future execution file was read before selection')
            return original_read(path)
        def guarded_load(path, *args, **kwargs):
            if Path(path).name == 'tape.npz':
                raise AssertionError('Future execution archive was loaded before selection')
            return original_load(path, *args, **kwargs)
        with patch.object(Path, 'read_bytes', guarded_read), patch.object(np, 'load', guarded_load):
            self.assertTrue(self.cache.exists())
            forecasts, plans, metadata = self.cache.load_inputs()
            with self.assertRaises(PermissionError):
                self.cache.load_tape()
        np.testing.assert_array_equal(forecasts, self.forecasts)
        self.assertFalse(forecasts.flags.writeable)
        self.assertEqual(set(plans), set(BASELINES))
        for plan in plans.values():
            self.assertNotIn('physical', plan)
            self.assertNotIn('source', plan)
        self.assertTrue(metadata['baseline_timings_cached'])
        tape = self.cache.load_tape(after_selection=True)
        self.assertEqual(tape.positions_by_id.shape, (3, 1, 2))
        self.assertFalse(tape.positions_by_id.flags.writeable)

    def test_immutable_existing_entry_is_not_overwritten(self):
        self.assertFalse(self.cache.exists())
        self.save()
        before = (self.cache.path/'metadata.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(before, (self.cache.path/'metadata.json').read_bytes())

    def test_tape_tampering_is_checked_only_after_selection(self):
        self.save()
        path = self.cache.path/'tape.npz'
        path.write_bytes(path.read_bytes()+b'tampered')
        self.cache.load_inputs()
        with self.assertRaisesRegex(CacheIntegrityError, 'tape was changed'):
            self.cache.load_tape(after_selection=True)

    def test_plan_and_metadata_tampering_fail_closed(self):
        self.save()
        path = self.cache.path/'plans.json'
        before = path.read_bytes()
        path.write_bytes(before+b' ')
        with self.assertRaises(CacheIntegrityError):
            self.cache.load_inputs()
        path.write_bytes(before)
        metadata = self.cache.path/'metadata.json'
        metadata.write_bytes(metadata.read_bytes()+b' ')
        with self.assertRaises(CacheIntegrityError):
            self.cache.exists()

    def test_wrong_trial_or_forecast_cannot_be_saved_under_another_key(self):
        self.row['seed'] = 8
        with self.assertRaisesRegex(CacheIntegrityError, 'seed/human'):
            self.save()
        self.row['seed'] = 7
        self.row['forecast_sha256'] = 'wrong-forecast-hash'
        with self.assertRaisesRegex(CacheIntegrityError, 'forecasts differ'):
            self.save()
        self.assertFalse(self.cache.exists())


if __name__ == '__main__':
    unittest.main()
