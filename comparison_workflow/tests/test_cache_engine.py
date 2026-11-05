"""A different new algorithm must run without recomputing cached baselines."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from comparison_workflow.cache import TrialCache
from comparison_workflow.engine import coverage, run_study


class CachedWorkflowTests(unittest.TestCase):
    def test_changed_algorithm_uses_same_baselines_and_reads_future_after_selection(self):
        if not shutil.which('g++') or not all(v['available'] for v in coverage().values()):
            self.skipTest('Fetch the pinned author sources and install a C++17 compiler for cached-engine integration')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'algorithm': 'dp', 'humans': [2], 'rounds': 1, 'workers': 1,
                'scenarios': 16, 'episodes': 30, 'candidates': 16, 'horizon': 8,
                'seed': 37, 'smoke': True, 'baseline_cache': str(root/'cache')}
            run_study(config, root/'first')
            marker = root/'candidate_finished'
            plugin = root/'new_planner.py'
            plugin.write_text('from pathlib import Path\n'
                'def plan(problem, forecasts, rng):\n'
                f'    Path({str(marker)!r}).touch()\n'
                '    return [(0,0),(0,1),(1,1),(2,1),(3,1),(3,0)]\n')
            config['algorithm'] = str(plugin)+':plan'
            load_tape = TrialCache.load_tape

            def guarded_tape(cache, **kwargs):
                self.assertTrue(marker.exists(), 'Future was read before new candidate selection')
                return load_tape(cache, **kwargs)

            with patch('comparison_workflow.engine.run_baseline', side_effect=AssertionError('Baseline reran')):
                with patch.object(TrialCache, 'load_tape', guarded_tape):
                    run_study(config, root/'second')
            first = json.loads((root/'first/trials.jsonl').read_text())
            second = json.loads((root/'second/trials.jsonl').read_text())
            self.assertFalse(first['cache_hit'])
            self.assertTrue(second['cache_hit'])
            self.assertEqual(first['baseline_cache_key'], second['baseline_cache_key'])
            self.assertNotEqual(first['paths']['candidate'], second['paths']['candidate'])
            for method in ('mprl', 'astar', 'mdp', 'rrt'):
                self.assertEqual(first['paths'][method], second['paths'][method])
                self.assertEqual(first['results'][method]['physical'], second['results'][method]['physical'])
            with np.load(root/'first'/first['tape']) as a, np.load(root/'second'/second['tape']) as b:
                for name in a.files:
                    np.testing.assert_array_equal(a[name], b[name])
            summary = json.loads((root/'second/summary.json').read_text())
            self.assertTrue(summary['complete'])
            self.assertTrue(summary['smoke_only'])
            self.assertFalse(summary['performance_evidence'])
            self.assertTrue(summary['baseline_timings_cached'])


if __name__ == '__main__':
    unittest.main()
