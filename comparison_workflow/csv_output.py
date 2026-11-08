"""Export one performance row per planner and benchmark configuration."""
from __future__ import annotations

import csv
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from .reporting import METHODS, _group
from .overall import CRITERIA, ScoreSettings, score_configuration


FIELDNAMES = (
    'configuration_id', 'paper_table', 'benchmark_suite', 'paper_configuration',
    'human_layout', 'layout_seed', 'human_starts_json', 'human_goals_json',
    'K', 'map_rows', 'map_cols', 'horizon',
    'method', 'mprl_variant', 'world_protocol', 'mdp_backend', 'availability', 'status', 'study_status', 'synthetic_smoke',
    'requested_trials', 'completed_trials',
    'mean_physical_events', 'mean_physical_events_goal_completed_only',
    'physical_success_pct', 'mean_source_events', 'source_success_pct',
    'goal_completion_pct', 'mean_physical_reward', 'mean_source_reward',
    'mean_path_steps', 'mean_planning_time_s', 'mean_planning_cpu_s',
    'mean_selection_time_s', 'mean_shared_forecast_time_s',
    'timing_mode', 'timing_source', 'timing_scope',
    'no_path_trials', 'over_budget_trials', 'incomplete_path_trials',
    'planning_failure_trials', 'planning_failure_reasons_json',
    'no_complete_candidate_trials', 'mprl_repair_diagnostics_json',
    'episodes', 'forecast_scenarios', 'candidate_limit', 'first_seed', 'last_seed',
    'shortest_path_steps', 'mean_completed_path_steps',
    *(f'utility_{criterion}' for criterion in CRITERIA),
    'overall_score', 'overall_score_status', 'metric_version',
    'score_weights_json', 'planning_budget_seconds',
)
NAMES = {'astar': 'A*', 'mdp': 'MDP', 'rrt': 'RRT*', 'mprl': 'MPRL', 'dqn': 'DQN'}


def _details(name, k, config, manifest, selected):
    if name is not None:
        details = next((dict(item) for item in manifest.get('configurations', ())
                        if item.get('id') == name), None)
        if details is None:
            from .configurations import configuration_details
            details = configuration_details(name)
    else:
        details = {'id': f'smoke_k{k}' if config.get('smoke') else f'table5_40x40_k{k}',
                   'humans': k, 'shape': [3, 4] if config.get('smoke') else [40, 40],
                   'horizon': config.get('horizon', 8 if config.get('smoke') else 80),
                   'paper_table': None if config.get('smoke') else 5}
        details['benchmark_suite'] = 'smoke' if config.get('smoke') else 'table5'
    if config.get('horizon_override') is not None:
        details['horizon'] = config['horizon_override']
    # Forecast dimensions describe what was actually generated, including an
    # explicit deadline override. Shape is scenarios x humans x frames x xy.
    horizons = {row['actual_forecast_shape'][2] - 1 for row in selected
                if row.get('actual_forecast_shape')}
    if len(horizons) > 1:
        raise ValueError(f'Inconsistent forecast deadlines in {details["id"]}')
    if horizons:
        details['horizon'] = horizons.pop()
    return details


def _timing_source(method, selected):
    flags = []
    for row in selected:
        result = row['results'][method]
        cached = bool(row.get('cache_hit'))
        if method == 'candidate':
            uses_forecasts = bool(result.get('uses_shared_forecasts',
                                             'shared_forecast_wall_seconds' in result))
            flags.append('fresh_selection_with_cached_forecast' if cached and uses_forecasts else 'fresh')
        else:
            flags.append('cached_historical' if cached else 'fresh')
    values = set(flags)
    return next(iter(values)) if len(values) == 1 else 'mixed_fresh_and_cached' if values else ''


def _reward(results, endpoint):
    values = [float(result[endpoint]['reward']) for result in results
              if result[endpoint].get('reward') is not None]
    if any(not math.isfinite(value) for value in values):
        raise ValueError('Invalid nonfinite reward')
    return statistics.mean(values) if values else None


def _shortest_path(selected):
    """Use measured problem geometry, never infer it from a chosen route."""
    values = [row.get('shortest_path_steps') for row in selected]
    present = {value for value in values if value is not None}
    if len(present) > 1:
        raise ValueError('Inconsistent shortest-path geometry in a configuration')
    return next(iter(present)) if values and all(value is not None for value in values) else None


def _score_status(record, config):
    if record['status'] != 'complete':
        return 'incomplete'
    if config.get('smoke'):
        return 'synthetic_smoke'
    parallel = record['timing_mode'] == 'parallel_diagnostic'
    cached = record['timing_source'] != 'fresh'
    if parallel and cached:
        return 'parallel_and_cached'
    if parallel:
        return 'parallel_diagnostic'
    return 'cached_timing' if cached else 'complete'


def write_comparison_csv(target, rows, manifest) -> list[dict]:
    """Write a single CSV, refusing to overwrite an existing destination.

    Fractions are converted to explicitly named percentage columns. Original
    source scores remain alongside the physical scores in the same row. A
    partial study is labeled incomplete, and unavailable DQN cells have blank
    measurements rather than invented zero scores. No supporting files are
    created by this function.
    """
    config = manifest.get('config', {})
    settings = ScoreSettings.from_config(config)
    rows = list(rows)
    named = config.get('configurations')
    if named is not None:
        groups = [(name, None) for name in named]
    else:
        counts = config.get('humans', sorted({row['humans'] for row in rows}))
        groups = [(None, int(k)) for k in counts]
    rounds = int(config.get('rounds', 0))
    if rounds < 1:
        raise ValueError('A positive requested trial count is required')
    expected_count = len(groups) * rounds
    identities = [(row.get('configuration_id') if named is not None else row.get('humans'),
                   row.get('seed')) for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate configuration/seed pairs cannot be exported')
    if named is not None and any(row.get('configuration_id') not in named for row in rows):
        raise ValueError('Unexpected configuration in comparison results')
    global_complete = (manifest.get('status') == 'complete'
                       and bool(manifest.get('coverage_complete', False))
                       and not manifest.get('run_error')
                       and len(rows) == expected_count
                       and not any('error' in row for row in rows))
    # Every recorded trial must contain every scheduled available method.
    global_complete = global_complete and all(
        all(method in row.get('results', {}) for method in METHODS) for row in rows)
    if 'seed' in config:
        expected_ids = {(name if named is not None else k, seed)
                        for index, (name, k) in enumerate(groups)
                        for seed in range(int(config['seed']) + index * rounds,
                                          int(config['seed']) + (index + 1) * rounds)}
        global_complete = global_complete and set(identities) == expected_ids
    else:
        global_complete = global_complete and all(
            sum(row.get('configuration_id') == name if named is not None
                else row.get('humans') == k for row in rows) == rounds
            for name, k in groups)
    algorithm = str(config.get('algorithm', 'dp'))
    candidate_name = 'DP' if algorithm == 'dp' else algorithm
    records = []
    for index, (name, k) in enumerate(groups):
        selected = [row for row in rows if (row.get('configuration_id') == name
                    if named is not None else row.get('humans') == k)]
        details = _details(name, k, config, manifest, selected)
        shortest = _shortest_path(selected)
        k = details['humans']
        if any(row.get('humans') != k for row in selected):
            raise ValueError(f'Human count differs from configuration {details["id"]}')
        if 'seed' in config:
            first_seed = int(config['seed']) + index * rounds
            last_seed = first_seed + rounds - 1
            seeds_valid = {row.get('seed') for row in selected} == set(range(first_seed, last_seed + 1))
        else:
            observed = [row['seed'] for row in selected]
            first_seed, last_seed = (min(observed), max(observed)) if observed else (None, None)
            seeds_valid = len(selected) == rounds
        common = {
            'configuration_id': details['id'], 'paper_table': details.get('paper_table'),
            'benchmark_suite': details.get('benchmark_suite', config.get('suite', 'paper')),
            'paper_configuration': details.get('paper_configuration', False),
            'human_layout': details.get('human_layout', ''),
            'layout_seed': details.get('layout_seed', ''),
            'human_starts_json': (json.dumps(details['human_starts'], separators=(',', ':'))
                                  if 'human_starts' in details else ''),
            'human_goals_json': (json.dumps(details['human_goals'], separators=(',', ':'))
                                 if 'human_goals' in details else ''),
            'K': k, 'map_rows': details['shape'][0], 'map_cols': details['shape'][1],
            'horizon': details['horizon'], 'requested_trials': rounds,
            'mprl_variant': config.get('mprl_variant', 'released'),
            'world_protocol': manifest.get('world_protocol', ''),
            'synthetic_smoke': bool(config.get('smoke', False)),
            'study_status': 'complete' if global_complete else 'incomplete',
            'episodes': config.get('episodes', 4000),
            'forecast_scenarios': config.get('scenarios', 2000),
            'candidate_limit': config.get('candidates', 2000),
            'first_seed': first_seed, 'last_seed': last_seed,
            'metric_version': settings.metric_version,
            'score_weights_json': settings.weights_json,
            'planning_budget_seconds': settings.planning_budget_seconds,
        }
        for method in METHODS:
            available = [row for row in selected if method in row.get('results', {})]
            results = [row['results'][method] for row in available]
            physical, source = _group(results, 'physical'), _group(results, 'source')
            pct = lambda value: None if value is None else 100 * value
            uses_forecasts = any(bool(result.get('uses_shared_forecasts',
                                     'shared_forecast_wall_seconds' in result)) for result in results)
            scope = ('shared_forecast_allocation_plus_selection' if uses_forecasts
                     else 'candidate_selection_only') if method == 'candidate' else 'direct_planning_excludes_preparation'
            if method == 'mprl' and config.get('mprl_variant') == 'repaired':
                scope = 'learner_setup_plus_simulator_setup_plus_source_planning'
            record = {
                **common, 'method': (candidate_name if method == 'candidate' else
                    'MPRL (repaired)' if method == 'mprl' and config.get('mprl_variant') == 'repaired'
                    else NAMES[method]),
                'mdp_backend': config.get('mdp_backend', 'native') if method == 'mdp' else '',
                'availability': 'available',
                'status': 'complete' if global_complete and seeds_valid and len(results) == rounds else 'incomplete',
                'completed_trials': len(results),
                'mean_physical_events': physical['mean_conflicts_all_trials'],
                'mean_physical_events_goal_completed_only': physical['mean_conflicts_goal_completed_only'],
                'physical_success_pct': pct(physical['collision_free_goal_success']),
                'mean_source_events': source['mean_conflicts_all_trials'],
                'source_success_pct': pct(source['collision_free_goal_success']),
                'goal_completion_pct': pct(physical['goal_completion_rate']),
                'mean_physical_reward': _reward(results, 'physical'),
                'mean_source_reward': _reward(results, 'source'),
                'mean_path_steps': physical['mean_executed_steps'],
                'mean_planning_time_s': physical['mean_planning_wall_seconds'],
                'mean_planning_cpu_s': physical['mean_planning_cpu_seconds'],
                'mean_selection_time_s': physical['mean_candidate_selection_wall_seconds'],
                'mean_shared_forecast_time_s': physical['mean_shared_forecast_wall_seconds'],
                'timing_mode': 'parallel_diagnostic' if int(config.get('workers', 1)) > 1 else 'sequential',
                'timing_source': _timing_source(method, available), 'timing_scope': scope,
                'no_path_trials': physical['failure_counts']['no_path'],
                'over_budget_trials': physical['failure_counts']['over_budget'],
                'incomplete_path_trials': physical['failure_counts']['incomplete_path'],
            }
            failures = [result.get('provenance', {}).get('planning_failure') for result in results]
            failures = [failure for failure in failures if failure]
            record['planning_failure_trials'] = len(failures)
            record['no_complete_candidate_trials'] = sum(bool(
                result.get('provenance', {}).get('no_complete_candidate')) for result in results)
            diagnostics = [result.get('provenance', {}).get('repair_diagnostics', {})
                           for result in results]
            aggregate = {}
            for key in sorted({key for value in diagnostics for key in value}):
                values = [float(value[key]) for value in diagnostics if key in value]
                if any(not math.isfinite(value) or value < 0 for value in values):
                    raise ValueError('Invalid repaired-MPRL diagnostic count')
                aggregate[key] = {'trials': len(values), 'sum': sum(values),
                    'min': min(values), 'mean': statistics.mean(values), 'max': max(values)}
            record['mprl_repair_diagnostics_json'] = json.dumps(aggregate,
                sort_keys=True, separators=(',', ':'))
            record['planning_failure_reasons_json'] = json.dumps(dict(Counter(
                f"{failure['stage']}/{failure['exception']}/{failure['state_kind']}: {failure['message']}"
                for failure in failures)), sort_keys=True, separators=(',', ':'))
            record['overall_score_status'] = _score_status(record, config)
            if record['status'] == 'complete' and shortest is None:
                record['overall_score_status'] = 'geometry_unavailable'
            elif record['status'] == 'complete':
                scored = score_configuration(results, shortest, settings)
                record.update({key: scored[key] for key in
                    ('overall_score', 'shortest_path_steps', 'mean_completed_path_steps')})
                record.update({f'utility_{criterion}': scored[criterion] for criterion in CRITERIA})
            records.append(record)
        if (details.get('paper_table') == 4 or 'dqn' in details.get('comparison_methods', [])) and not any('dqn' in row.get('results', {}) for row in selected):
            records.append({**common, 'method': 'DQN',
                            'availability': 'author_implementation_unavailable',
                            'status': 'unavailable', 'completed_trials': 0,
                            'overall_score_status': 'unavailable'})
    target = Path(target)
    with target.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(records)
    return records
