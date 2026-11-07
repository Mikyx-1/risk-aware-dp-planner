"""Native MDP preserves paired execution and has an independent cache identity."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from comparison_workflow import engine


def config(**changes):
    values = {'algorithm': 'dp', 'humans': [2], 'rounds': 1, 'workers': 1,
              'scenarios': 16, 'episodes': 30, 'candidates': 16, 'horizon': 8,
              'seed': 37, 'smoke': True, 'mdp_backend': 'native'}
    values.update(changes)
    return values


class MdpBackendTests(unittest.TestCase):
    def test_reference_and_native_keep_all_five_paths_and_execution_tapes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for backend in ('python', 'native'):
                result = engine.run_study(config(mdp_backend=backend), folder/backend)
                self.assertTrue(result['complete'])
            original, native = [json.loads((folder/backend/'trials.jsonl').read_text())
                                for backend in ('python', 'native')]
            self.assertEqual(original['paths'], native['paths'])
            self.assertEqual(original['forecast_sha256'], native['forecast_sha256'])
            for method in engine.METHODS:
                self.assertEqual(original['results'][method]['physical'],
                                 native['results'][method]['physical'])
                self.assertEqual(original['results'][method]['source'],
                                 native['results'][method]['source'])
            for row, backend in ((original, 'python'), (native, 'native')):
                self.assertTrue(row['all_paths_selected_before_execution'])
                self.assertTrue(row['source_evaluator_exact'])
                self.assertEqual(row['results']['mdp']['provenance']['mdp_backend'], backend)
            with np.load(folder/'python'/original['tape']) as left, \
                    np.load(folder/'native'/native['tape']) as right:
                self.assertEqual(set(left.files), set(right.files))
                for name in left.files:
                    np.testing.assert_array_equal(left[name], right[name])
            manifest = json.loads((folder/'native'/'manifest.json').read_text())
            frozen = manifest['source_sha256']
            for filename in ('mdp_native.py', 'mdp_acceleration_kernel.cpp'):
                matches = [name for name in frozen if Path(name).name == filename]
                self.assertEqual(len(matches), 1)
                self.assertEqual(frozen[matches[0]], engine.digest(matches[0]))

    def test_cache_key_changes_with_backend_and_native_kernel_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = config(baseline_cache=directory)
            problem = engine.make_problem(2, settings)
            base = SimpleNamespace(implementation_hashes=lambda *args: {})
            with patch.object(engine, 'coverage', return_value={}):
                native = engine._trial_cache(problem, 37, settings, base)
                original = engine._trial_cache(problem, 37,
                                                dict(settings, mdp_backend='python'), base)
                real_digest = engine.digest

                def changed_kernel(path):
                    return ('0'*64 if Path(path).name == 'mdp_acceleration_kernel.cpp'
                            else real_digest(path))

                with patch.object(engine, 'digest', side_effect=changed_kernel):
                    changed = engine._trial_cache(problem, 37, settings, base)
            self.assertNotEqual(native.key, original.key)
            self.assertNotEqual(native.key, changed.key)
            self.assertEqual(native.problem['mdp_backend'], 'native')
            self.assertEqual(original.problem['mdp_backend'], 'python')

    def test_native_kernel_change_during_study_fails_the_source_seal(self):
        changed = False
        real_digest = engine.digest

        def digest(path):
            if changed and Path(path).name == 'mdp_acceleration_kernel.cpp':
                return '0'*64
            return real_digest(path)

        def trial(k, seed, settings, folder):
            nonlocal changed
            changed = True
            score = {'conflicts': 0, 'success': 1, 'reached_goal': True, 'reward': 2.}
            value = {'status': 'planned', 'path_steps': 3, 'planned_steps': 3,
                     'physical': dict(score), 'source': dict(score),
                     'planning_wall_seconds': .1, 'planning_cpu_seconds': .1}
            return {'humans': k, 'seed': seed,
                    'results': {method: copy.deepcopy(value) for method in engine.METHODS}}

        available = {method: {'available': True} for method in engine.METHODS[:-1]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'study'
            with patch.object(engine, 'digest', side_effect=digest):
                with self.assertRaisesRegex(RuntimeError, 'source changed'):
                    engine.run_study(config(), output, trial_runner=trial,
                                     availability=available)
            self.assertEqual(json.loads((output/'manifest.json').read_text())['status'], 'failed')
            self.assertFalse(json.loads((output/'summary.json').read_text())['complete'])


if __name__ == '__main__':
    unittest.main()
