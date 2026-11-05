#!/usr/bin/env python3
"""Compare a new fixed-path algorithm with every method in paper Table 5."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

# Set limits before importing NumPy/native helpers. Worker processes inherit them.
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'


def main():
    from comparison_workflow.engine import coverage, run_study
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', default='dp', help='dp, file.py:plan or package.module:plan')
    parser.add_argument('--humans', default='2,4,6,8,10', help='Table 5 human counts')
    parser.add_argument('--rounds', type=int, default=100, help='Paired trials per K (paper: 100)')
    parser.add_argument('--workers', type=int, default=1, help='Use 1 for interpretable sequential planning times')
    parser.add_argument('--seed', type=int, default=20261105, help='First seed; disjoint ranges are allocated per K')
    parser.add_argument('--scenarios', type=int, default=2000)
    parser.add_argument('--episodes', type=int, default=4000)
    parser.add_argument('--candidates', type=int, default=2000)
    parser.add_argument('--horizon', type=int, default=80)
    parser.add_argument('--baseline-source-dir', type=Path, help='External pinned author-source cache')
    parser.add_argument('--baseline-cache', type=Path,
        default=Path(__file__).resolve().parent/'comparison_cache', help='Reuse verified baseline quality data')
    parser.add_argument('--no-cache', action='store_true', help='Recompute all baselines for fresh timing measurements')
    parser.add_argument('--output', type=Path, help='New directory; existing runs are never overwritten')
    parser.add_argument('--check', action='store_true', help='Check all Table 5 sources without running planners')
    parser.add_argument('--fetch-baselines', action='store_true', help='Download and verify pinned author sources, then exit')
    parser.add_argument('--offline', action='store_true', help='Require cached sources; never download missing baselines')
    parser.add_argument('--smoke', action='store_true', help='Fast synthetic wiring test, not paper performance evidence')
    args = parser.parse_args()
    from comparison_workflow.sources import fetch_sources
    if args.fetch_baselines:
        if args.offline:
            parser.error('--fetch-baselines cannot be combined with --offline')
        try:
            fetch_sources(args.baseline_source_dir)
        except Exception as error:
            print(f'Baseline setup failed: {error}', file=sys.stderr)
            return 2
        print(json.dumps({'complete': True, 'baselines': coverage(args.baseline_source_dir)}, indent=2))
        return 0
    if args.check:
        result = coverage(args.baseline_source_dir)
        print(json.dumps({'complete': all(v['available'] for v in result.values()), 'baselines': result}, indent=2))
        return 0 if all(v['available'] for v in result.values()) else 2
    if not args.offline:
        try:
            fetch_sources(args.baseline_source_dir)
        except Exception as error:
            print(f'Baseline setup failed: {error}', file=sys.stderr)
            return 2
    config = vars(args).copy()
    config['humans'] = [int(value) for value in args.humans.split(',')]
    config.pop('output')
    config.pop('check')
    config.pop('fetch_baselines')
    config.pop('offline')
    config['baseline_cache'] = None if args.no_cache else str(args.baseline_cache.resolve())
    config.pop('no_cache')
    if args.baseline_source_dir:
        config['baseline_source_dir'] = str(args.baseline_source_dir.resolve())
    if args.smoke:
        config.update(humans=[2], rounds=1, horizon=8, episodes=30, scenarios=16, candidates=16, workers=1)
    root = Path(__file__).resolve().parent
    output = args.output or root/'comparison_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    try:
        result = run_study(config, output)
    except (Exception, KeyboardInterrupt) as error:
        print(f'Comparison incomplete: {error}', file=sys.stderr)
        return 1
    print(json.dumps({'complete': result['complete'], 'trials': result['trials'],
        'report': str(output.resolve()/'report.md'), 'csv': str(output.resolve()/'results.csv')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
