#!/usr/bin/env python3
"""Benchmark two checkouts on identical full-budget grid trials.

Example: python benchmark_comparison.py --before-root /tmp/before \
    --rounds 10 --workers auto --output comparison_speedup.json

Runs the reference sequentially, then the current checkout sequentially and
with the requested worker count. Checks paths, forecasts, execution tapes and
scores exactly. Author source inputs are shared; result caches are disabled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent


def canonical_trials(study):
    import numpy as np

    records = []
    for line in (study / 'trials.jsonl').read_text().splitlines():
        row = json.loads(line)
        tape = {}
        with np.load(study / row['tape']) as arrays:
            for name in sorted(arrays.files):
                array = np.ascontiguousarray(arrays[name])
                tape[name] = {'shape': list(array.shape), 'dtype': str(array.dtype),
                              'sha256': hashlib.sha256(array.tobytes()).hexdigest()}
        records.append({
            **{key: row[key] for key in ('configuration_id', 'humans', 'seed',
                'paths', 'forecast_sha256', 'actual_forecast_shape',
                'all_paths_selected_before_execution', 'source_evaluator_exact')},
            'tape': tape,
            'results': {method: {key: value[key] for key in
                ('status', 'planned_steps', 'path_steps', 'reached_goal', 'source', 'physical')}
                for method, value in row['results'].items()},
        })
    return sorted(records, key=lambda record: (record['configuration_id'], record['seed']))


def run_checkout(args):
    # Do this before NumPy or any native library is imported.
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'
    sys.path.insert(0, str(args.run_checkout))
    from comparison_workflow.configurations import select_configurations
    from comparison_workflow.engine import run_study

    config = {'algorithm': 'dp', 'configurations': select_configurations('grid'),
        'suite': 'grid', 'rounds': args.rounds, 'workers': args.workers,
        'seed': 20261105, 'scenarios': 2000, 'episodes': 4000, 'candidates': 2000,
        'horizon': 80, 'horizon_override': None, 'mdp_backend': 'native',
        'baseline_source_dir': str(args.baseline_source_dir), 'baseline_cache': None}
    before = time.perf_counter()
    result = run_study(config, args.study_output)
    elapsed = time.perf_counter() - before
    records = canonical_trials(args.study_output)
    manifest = json.loads((args.study_output / 'manifest.json').read_text())
    payload = {'wall_seconds': elapsed, 'trials': result['trials'],
        'workers': args.workers, 'records': records,
        'canonical_sha256': hashlib.sha256(json.dumps(records, sort_keys=True,
            separators=(',', ':')).encode()).hexdigest(),
        'source_sha256': manifest['source_sha256']}
    (args.study_output / 'benchmark.json').write_text(json.dumps(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before-root', type=Path,
                        help='Reference checkout containing the original comparison_workflow')
    parser.add_argument('--rounds', type=int, default=10,
                        help='Full-budget paired trials per configuration (default: 10; 180 total)')
    parser.add_argument('--workers', default='auto',
                        help='Optimized parallel workers (default: auto, as in compare.py)')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--baseline-source-dir', type=Path, default=ROOT / '.comparison_sources')
    parser.add_argument('--output', type=Path, default=ROOT / 'comparison_speedup.json')
    parser.add_argument('--run-checkout', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--study-output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.rounds, args.repeats) < 1:
        parser.error('rounds and repeats must be positive')
    args.baseline_source_dir = args.baseline_source_dir.resolve()
    if args.run_checkout:
        # The parent already resolves auto. Avoid importing the current
        # comparison_workflow package before the reference checkout is chosen.
        args.workers = int(args.workers)
        if args.workers < 1:
            parser.error('workers must be positive')
        run_checkout(args)
        return 0
    from comparison_workflow.parallelism import worker_count
    try:
        args.workers = worker_count(args.workers, 18 * args.rounds)
    except ValueError as error:
        parser.error(str(error))
    if not args.before_root or not (args.before_root / 'comparison_workflow/engine.py').is_file():
        parser.error('--before-root must contain the original comparison_workflow/engine.py')
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    runs = []
    with tempfile.TemporaryDirectory(prefix='comparison_benchmark_') as directory:
        directory = Path(directory)
        for repeat in range(args.repeats):
            variants = [('before', args.before_root.resolve(), 1),
                        ('after_sequential', ROOT, 1), ('after_parallel', ROOT, args.workers)]
            reference = None
            for variant, checkout, workers in variants:
                study = directory / f'{repeat}_{variant}'
                command = [sys.executable, str(Path(__file__).resolve()),
                    '--run-checkout', str(checkout), '--study-output', str(study),
                    '--rounds', str(args.rounds), '--workers', str(workers),
                    '--baseline-source-dir', str(args.baseline_source_dir)]
                print(f'Benchmark {repeat + 1}/{args.repeats}: {variant}, workers={workers}', flush=True)
                subprocess.run(command, check=True, cwd=checkout)
                measurement = json.loads((study / 'benchmark.json').read_text())
                records = measurement.pop('records')
                if reference is None:
                    reference = records
                elif records != reference:
                    # Retain the failing data so a regression can be investigated.
                    failure = args.output.with_suffix('.mismatch.json')
                    failure.write_text(json.dumps({'before': reference, variant: records}, indent=2))
                    raise AssertionError(f'{variant} differs from reference; details: {failure}')
                runs.append({'repeat': repeat + 1, 'variant': variant,
                             'exact_outputs_match': True, **measurement})
                print(json.dumps({key: value for key, value in runs[-1].items()
                                  if key != 'source_sha256'}), flush=True)
    for repeat in range(args.repeats):
        selected = [run for run in runs if run['repeat'] == repeat + 1]
        baseline = selected[0]['wall_seconds']
        for run in selected:
            run['speedup'] = baseline / run['wall_seconds']
    cpu_model = platform.processor()
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        cpu_model = next((line.split(':', 1)[1].strip()
                          for line in cpuinfo.read_text().splitlines()
                          if line.startswith('model name')), cpu_model)
    report = {'rounds_per_configuration': args.rounds, 'configurations': 18,
        'scenarios': 2000, 'episodes': 4000, 'candidates': 2000,
        'before_root': str(args.before_root.resolve()), 'after_root': str(ROOT),
        'environment': {'python': sys.version, 'platform': platform.platform(),
            'cpu_model': cpu_model,
            'logical_cpus': os.cpu_count(),
            'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None},
        'cache_enabled': False,
        'timing_scope': 'End-to-end run_study including preparation and reports; excludes Python startup and output-equivalence checking',
        'equivalence': 'Exact paths, forecast hashes, execution tape arrays, planner statuses and source/physical scores',
        'runs': runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'output': str(args.output.resolve()), 'runs': [
        {key: value for key, value in run.items() if key != 'source_sha256'}
        for run in runs]}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
