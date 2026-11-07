"""A comparison checkout must not reach into the original research workspace."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from comparison_workflow.engine import METHODS, coverage


ROOT = Path(__file__).resolve().parents[2]


class CheckoutPortabilityTests(unittest.TestCase):
    def test_isolated_checkout_uses_only_external_pinned_source_cache(self):
        source_cache = ROOT/'.comparison_sources'
        if not shutil.which('g++'):
            self.skipTest('A C++17 compiler is required for the source-compatible native adapters')
        if not source_cache.is_dir() or not all(v['available'] for v in coverage(source_cache).values()):
            self.skipTest('Fetch all pinned author sources before running the isolated-checkout integration test')
        with tempfile.TemporaryDirectory(prefix='paper_compare_checkout_') as temporary:
            folder = Path(temporary)
            checkout, external = folder/'checkout', folder/'external_sources'
            shutil.copytree(ROOT, checkout, ignore=shutil.ignore_patterns(
                '.git', '__pycache__', '.comparison_sources', 'research_candidates',
                'comparison_runs', 'comparison_cache', '*.egg-info', 'build', 'dist',
                '*.so', '*.npz', '*.jsonl', '*.csv'))
            shutil.copytree(source_cache, external)
            existing_json = {path.name for path in checkout.glob('*.json')}
            self.assertFalse((checkout/'research_candidates').exists())
            self.assertFalse((checkout/'.comparison_sources').exists())
            env = os.environ.copy()
            env['PYTHONPATH'] = str(checkout/'src')
            env['PYTHONNOUSERSITE'] = '1'
            common = [sys.executable, str(checkout/'compare.py'),
                      '--baseline-source-dir', str(external)]
            check = subprocess.run(common+['--check'], cwd=checkout, env=env,
                capture_output=True, text=True, timeout=60)
            self.assertEqual(check.returncode, 0, check.stdout+'\n'+check.stderr)
            self.assertTrue(json.loads(check.stdout)['complete'])
            output = folder/'default_dp.csv'
            run = subprocess.run(common+['--smoke', '--no-cache', '--output', str(output)],
                cwd=checkout, env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(run.returncode, 0, run.stdout+'\n'+run.stderr)
            with output.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row['method'] for row in rows}, {'DP', 'A*', 'MDP', 'RRT*', 'MPRL (repaired)'})
            self.assertTrue(all(row['status'] == 'complete' for row in rows))
            self.assertTrue(all(row['synthetic_smoke'] == 'True' for row in rows))
            self.assertNotIn('research_candidates', output.read_text())
            self.assertNotIn(str(ROOT), output.read_text())
            self.assertEqual({path.name for path in checkout.glob('*.json')}, existing_json)
            self.assertFalse((folder/'default_dp').exists())
            plugin = checkout/'new_algorithm.py'
            path = [(0,0), (0,1), (1,1), (2,1), (3,1), (3,0)]
            plugin.write_text('def plan(problem, forecasts, rng):\n'
                              f'    return {path!r}\n')
            custom_output = folder/'custom.csv'
            custom = subprocess.run(common+['--smoke', '--no-cache', '--algorithm',
                str(plugin)+':plan', '--output', str(custom_output)], cwd=checkout,
                env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(custom.returncode, 0, custom.stdout+'\n'+custom.stderr)
            with custom_output.open(newline='') as stream:
                custom_rows = list(csv.DictReader(stream))
            custom_row = next(row for row in custom_rows if row['method'] == str(plugin)+':plan')
            self.assertEqual(float(custom_row['mean_path_steps']), len(path)-1)
            self.assertTrue(all(row['status'] == 'complete' for row in custom_rows))
            self.assertFalse((checkout/'research_candidates').exists())
            self.assertFalse((checkout/'.comparison_sources').exists())


if __name__ == '__main__':
    unittest.main()
