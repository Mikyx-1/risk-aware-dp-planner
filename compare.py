#!/usr/bin/env python3
"""Write performance and overall-score CSVs for map × human configurations.

Runs recovered A*, MDP, RRT and the selected MPRL variant. Missing author DQN is explicitly
marked unavailable; generated grid layouts extend the original paper settings.
"""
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
    from comparison_workflow.engine import coverage
    from comparison_workflow.csv_runner import run_csv_study
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', default='dp', help='dp, file.py:plan or package.module:plan')
    parser.add_argument('--suite', choices=('grid', 'paper', 'table5', 'extended', 'scaled'), default='grid',
        help='grid: map sizes × K (default); paper: original eight settings; scaled: generated 50×50/100×100 warehouses')
    parser.add_argument('--maps', help='Comma-separated map sizes: 10,20,40 for grid; 50,100 for scaled')
    parser.add_argument('--humans', help='Comma-separated K values (1..10), for grid, table5 or scaled')
    parser.add_argument('--layout-seeds', help='Comma-separated human-layout seeds (grid only; default: 20261107)')
    parser.add_argument('--rounds', type=int, default=100, help='Paired trials per configuration (default: 100)')
    parser.add_argument('--workers', default='auto',
        help='Parallel trials: auto (default, up to 12 available CPUs), or a positive integer; use 1 for isolated planning times')
    parser.add_argument('--seed', type=int, default=20261105, help='First execution seed; disjoint ranges per configuration')
    parser.add_argument('--scenarios', type=int, default=2000)
    parser.add_argument('--episodes', type=int, default=4000)
    parser.add_argument('--mprl-variant', choices=('released', 'repaired'), default='repaired',
        help='repaired (default): labeled generator repair with independent world RNG; released: unchanged source behavior')
    parser.add_argument('--mdp-backend', choices=('native', 'python'), default='native',
        help='Source-equivalent native training (default), or the original Python learner')
    parser.add_argument('--candidates', type=int, default=2000)
    parser.add_argument('--horizon', type=int, help='Explicit override; paper defaults are 20/40/80 by map size')
    parser.add_argument('--baseline-source-dir', type=Path, help='External pinned author-source cache')
    parser.add_argument('--baseline-cache', type=Path,
        help='Optional baseline cache; reused timings are labeled historical in the CSV')
    parser.add_argument('--no-cache', action='store_true', help='Recompute all baselines for fresh timing measurements')
    parser.add_argument('--baseline-failures', choices=('abort', 'record'), default='abort',
        help='abort (default), or record documented MPRL missing-Q failures as unsuccessful no-path trials')
    parser.add_argument('--output', type=Path, help='Output .csv file; existing files are never overwritten')
    parser.add_argument('--score-weights',
        help='Five comma-separated weights: safe success, completion, collision avoidance, path efficiency, planning efficiency (default: 0.50,0.15,0.25,0.09,0.01)')
    parser.add_argument('--planning-budget-seconds', type=float, default=.1,
        help='Runtime normalization budget for the overall metric (default: 0.1 seconds)')
    parser.add_argument('--check', action='store_true', help='Check all Table 5 sources without running planners')
    parser.add_argument('--list-configs', action='store_true', help='Print selected map/K/deadline settings and exit')
    parser.add_argument('--fetch-baselines', action='store_true', help='Download and verify pinned author sources, then exit')
    parser.add_argument('--offline', action='store_true', help='Require cached sources; never download missing baselines')
    parser.add_argument('--smoke', action='store_true', help='Fast synthetic wiring test, not paper performance evidence')
    args = parser.parse_args()
    from comparison_workflow.configurations import configuration_details, select_configurations
    from comparison_workflow.overall import CRITERIA, ScoreSettings
    from comparison_workflow.parallelism import worker_count
    try:
        humans = None if args.humans is None else [int(value) for value in args.humans.split(',')]
        maps = None if args.maps is None else [int(value) for value in args.maps.split(',')]
        layout_seeds = None if args.layout_seeds is None else [int(value) for value in args.layout_seeds.split(',')]
        configurations = select_configurations(args.suite, humans,
            map_sizes=maps, layout_seeds=layout_seeds)
        args.workers = worker_count(args.workers, len(configurations)*args.rounds)
        weights = None
        if args.score_weights is not None:
            values = [float(value) for value in args.score_weights.split(',')]
            if len(values) != len(CRITERIA):
                raise ValueError('--score-weights requires exactly five weights')
            weights = dict(zip(CRITERIA, values))
        scoring = ScoreSettings(weights=weights,
                                planning_budget_seconds=args.planning_budget_seconds)
        args.score_weights = dict(scoring.weights)
    except ValueError as error:
        parser.error(str(error))
    if args.list_configs:
        print(json.dumps({'suite': args.suite,
            'configurations': [configuration_details(name) for name in configurations],
            'total_configurations': len(configurations), 'paired_trials': len(configurations)*args.rounds,
            'dqn': 'Author implementation not identified; unavailable methods are explicit in the CSV'}, indent=2))
        return 0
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
        print(json.dumps({'complete': all(v['available'] for v in result.values()),
            'meaning_of_complete': 'All four available author baselines are verified; DQN is separate',
            'baselines': result, 'configurations': [configuration_details(name) for name in configurations],
            'dqn': {'available': False, 'required_for': 'Table 4 and additional grid experiments',
                    'status': 'author_implementation_not_identified'}}, indent=2))
        return 0 if all(v['available'] for v in result.values()) else 2
    if not args.offline:
        try:
            fetch_sources(args.baseline_source_dir)
        except Exception as error:
            print(f'Baseline setup failed: {error}', file=sys.stderr)
            return 2
    config = vars(args).copy()
    config['configurations'] = configurations
    config['maps'] = maps
    config['layout_seeds'] = layout_seeds
    config['humans'] = [configuration_details(name)['humans'] for name in configurations]
    config['horizon_override'] = args.horizon
    config['horizon'] = args.horizon or 80
    config.pop('output')
    config.pop('check')
    config.pop('list_configs')
    config.pop('fetch_baselines')
    config.pop('offline')
    config['baseline_cache'] = (str(args.baseline_cache.resolve())
        if args.baseline_cache is not None and not args.no_cache else None)
    config.pop('no_cache')
    if args.baseline_source_dir:
        config['baseline_source_dir'] = str(args.baseline_source_dir.resolve())
    if args.smoke:
        config.update(humans=[2], rounds=1, horizon=8, episodes=30, scenarios=16, candidates=16, workers=1)
        config.pop('configurations')
    root = Path(__file__).resolve().parent
    output = args.output or root/'comparison_runs'/datetime.now().strftime('results_%Y%m%d_%H%M%S_%f.csv')
    try:
        result = run_csv_study(config, output)
    except (Exception, KeyboardInterrupt) as error:
        print(f'Comparison incomplete: {error}', file=sys.stderr)
        for note in getattr(error, '__notes__', ()):
            print(note, file=sys.stderr)
        return 1
    print(f"CSV: {result['csv']}")
    print(f"Overall scores: {result['overall_csv']}")
    print(f"Metric settings: {result['metric_json']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
