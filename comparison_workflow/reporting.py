"""Report paired fixed-path evaluations without hiding unsuccessful planners."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


METHODS = ('candidate', 'astar', 'mdp', 'rrt', 'mprl')
NAMES = {'candidate': 'New algorithm', 'astar': 'Authors’ recovered A*',
         'mdp': 'Authors’ recovered MDP', 'rrt': 'Authors’ recovered RRT*',
         'mprl': 'Released MPRL'}
STATUSES = {'planned', 'no_path', 'over_budget', 'incomplete_path'}


def method_names(config):
    names = dict(NAMES)
    if config.get('mprl_variant', 'released') == 'repaired':
        names['mprl'] = 'MPRL (repaired)'
    return names


def _mean(values):
    return float(statistics.mean(values)) if values else None


def _finite(value, label, *, nonnegative=False):
    value = float(value)
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f'Invalid {label}: {value}')
    return value


def _paired(values):
    """Keep uncertainty transparent without assuming a count distribution."""
    return {'mean': _mean(values), 'trials': len(values),
            'standard_error': (statistics.stdev(values)/math.sqrt(len(values))
                               if len(values) > 1 else None)}


def _group(results, endpoint):
    values = [result[endpoint] for result in results]
    contacts = [_finite(v['conflicts'], 'contact count', nonnegative=True) for v in values]
    success = [int(bool(v['success'])) for v in values]
    completed = [int(bool(v['reached_goal'])) for v in values]
    for c, s, g in zip(contacts, success, completed):
        if s != int(c == 0 and g):
            raise ValueError('Collision-free goal success disagrees with contacts/completion')
    wall = [_finite(r['planning_wall_seconds'], 'planning wall seconds', nonnegative=True) for r in results]
    cpu = [_finite(r['planning_cpu_seconds'], 'planning CPU seconds', nonnegative=True) for r in results]
    failures = Counter(r['status'] for r in results)
    if set(failures)-STATUSES:
        raise ValueError('Unknown planner status in completed outcome records')
    return {'trials': len(values), 'mean_conflicts_all_trials': _mean(contacts),
        'mean_conflicts_goal_completed_only': _mean([c for c, g in zip(contacts, completed) if g]),
        'collision_free_goal_success': _mean(success), 'goal_completion_rate': _mean(completed),
        'total_conflicts': sum(contacts), 'collision_free_goal_trials': sum(success),
        'goal_completed_trials': sum(completed),
        'failure_counts': {name: failures[name] for name in sorted(STATUSES) if name != 'planned'},
        'mean_executed_steps': _mean([int(r['path_steps']) for r in results]),
        'mean_source_planned_steps': _mean([int(r['planned_steps']) for r in results]),
        'mean_planning_wall_seconds': _mean(wall), 'mean_planning_cpu_seconds': _mean(cpu),
        'mean_candidate_selection_wall_seconds': _mean([
            float(r['selection_wall_seconds']) for r in results if r.get('selection_wall_seconds') is not None]),
        'mean_shared_forecast_wall_seconds': _mean([
            float(r['shared_forecast_wall_seconds']) for r in results if r.get('shared_forecast_wall_seconds') is not None])}


def _comparisons(rows, endpoint):
    result = {}
    for baseline in METHODS[1:]:
        pairs = [(r['results'][baseline][endpoint], r['results']['candidate'][endpoint])
                 for r in rows if baseline in r.get('results', {}) and 'candidate' in r.get('results', {})]
        result[baseline] = {
            'baseline_minus_candidate_mean_conflicts': _paired([float(b['conflicts'])-float(c['conflicts']) for b, c in pairs]),
            'candidate_minus_baseline_success': _paired([int(bool(c['success']))-int(bool(b['success'])) for b, c in pairs]),
            'candidate_minus_baseline_goal_completion': _paired([int(bool(c['reached_goal']))-int(bool(b['reached_goal'])) for b, c in pairs]),
        }
    return result


def _number(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'


def _percent(value):
    return '—' if value is None else f'{100*value:.1f}%'


def write_reports(output: Path, rows: list, manifest: dict) -> dict:
    """Write summary.json, results.csv and report.md for all five methods.

    No-path, over-budget and incomplete-route outcomes remain in denominators.
    Contact counts among goal-completed trials are also supplied, since zero
    motion must not be presented as a successful collision-avoidance result.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = manifest.get('config', {})
    names = method_names(config)
    repaired = config.get('mprl_variant', 'released') == 'repaired'
    named = config.get('configurations')
    if named is not None:
        from .configurations import configuration_details
        groups = [(name, configuration_details(name)) for name in named]
        if config.get('horizon_override') is not None:
            groups = [(name, {**details, 'horizon': config['horizon_override']}) for name, details in groups]
    else:
        counts = [int(k) for k in config.get('humans', sorted({r['humans'] for r in rows}))]
        groups = [(str(k), {'humans': k}) for k in counts]
    rounds = int(config.get('rounds', 0))
    expected = len(groups)*rounds
    coverage = bool(manifest.get('coverage_complete', False))
    issues = []
    if not coverage:
        issues.append('Table 5 baseline source coverage is not complete')
    identities = [(r.get('configuration_id') if named is not None else int(r['humans']), int(r['seed'])) for r in rows]
    if len(set(identities)) != len(identities):
        issues.append('Duplicate human-count/seed pairs')
    if len(rows) != expected:
        issues.append(f'Expected {expected} trials; received {len(rows)}')
    if manifest.get('run_error'):
        issues.append(str(manifest['run_error']))
    grouped = {}
    for key, details in groups:
        k = details['humans']
        selected = [r for r in rows if (r.get('configuration_id') == key if named is not None else int(r['humans']) == k)]
        if len(selected) != rounds:
            issues.append(f'{key}: expected {rounds} trials, received {len(selected)}')
        if any(int(row['humans']) != k for row in selected):
            issues.append(f'{key}: trial human count differs from configuration')
        per_method = {}
        for method in METHODS:
            available = [r['results'][method] for r in selected if method in r.get('results', {})]
            if len(available) != len(selected):
                issues.append(f'K={k}: missing {method} outcome records')
            per_method[method] = {'physical': _group(available, 'physical'),
                                  'source': _group(available, 'source')}
        grouped[key] = {**details, 'humans': k, 'trials': len(selected), 'methods': per_method,
            'paired_physical': _comparisons(selected, 'physical'),
            'paired_source': _comparisons(selected, 'source')}
    parallel = int(config.get('workers', 1)) > 1
    smoke = bool(config.get('smoke', False))
    cached = bool(config.get('baseline_cache')) and any(bool(row.get('cache_hit')) for row in rows)
    timing = [
        'Parallel worker timings are diagnostic only; use workers=1 for a sequential implementation comparison.'
            if parallel else 'Sequential workflow timing is implementation-specific; it is not a reproduction of Table 5 hardware measurements.',
        ('MPRL (repaired) includes generator repairs, legal-action cache setup and human simulator setup in planning time. Shared forecast allocation includes human simulator setup. It is not source-equivalent; forecasting and execution use independent private RNG streams.' if repaired else
         'Released MPRL uses a source-equivalent accelerated adapter and the original RNG carryover.') + ' MDP uses source-equivalent native training by default, or the original Python learner with --mdp-backend python.',
        'Candidate planning cost includes the recorded shared-forecast allocation and candidate selection; component sums must not be called a direct standalone timer.',
        'Compilation/loading/environment setup policy is recorded in the manifest; wall time does not imply exclusive CPU ownership.',
    ]
    if cached:
        timing.append('Baseline costs and any shared-forecast cost allocation came from a prior quality-cache run and are not fresh timing measurements. Candidate selection is fresh; use --no-cache to measure all baselines again.')
    summary = {'complete': not issues, 'coverage_complete': coverage, 'methods': list(METHODS),
        'mprl_variant': config.get('mprl_variant', 'released'),
        'world_protocol': manifest.get('world_protocol'),
        'trials': len(rows), 'expected_trials': expected, 'issues': issues, 'counts': grouped,
        'smoke_only': smoke, 'performance_evidence': not issues and not smoke,
        'primary_scoring': 'Stable-human-ID physical vertex/head-on contact counts and collision-free goal success',
        'secondary_scoring': 'Original source evaluator, reported separately',
        'paired_uncertainty': 'Paired mean and empirical standard error per human count; no distribution-free or multiple-comparison significance claim',
        'timing_is_parallel_diagnostic': parallel, 'baseline_timings_cached': cached,
        'timing_qualifications': timing,
        'manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest(),
        'publication_fidelity': 'Recovered authors’ Table 5 implementations; exact final published numerical reproduction is unverified. Archived A* and RRT* use static geometry without the manuscript conflict-cost term.',
    }
    if repaired:
        summary['publication_fidelity'] = ('MPRL (repaired) is a modified baseline and uses an independent-world RNG protocol. Its studies are not paired with released-source studies. Exact published numeric reproduction is not claimed. Archived A* and RRT* use static geometry without the manuscript conflict-cost term.')
    if named is not None:
        from .configurations import PAPER_CONFIGURATIONS
        missing_methods = list(manifest.get('missing_paper_methods', []))
        summary.update(configurations=grouped,
            missing_paper_methods=missing_methods,
            requested_available_methods_complete=not issues,
            paper_method_coverage_complete=not missing_methods,
            missing_paper_configurations=sorted(set(PAPER_CONFIGURATIONS)-set(named)),
            full_paper_reproduction_complete=(not issues and not missing_methods
                and not repaired and set(PAPER_CONFIGURATIONS).issubset(named)),
            dqn_status=manifest.get('dqn_status'))
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    fields = ['configuration_id', 'grid', 'horizon', 'humans', 'method', 'availability', 'scoring', 'trials', 'mean_conflicts_all_trials',
        'mean_conflicts_goal_completed_only', 'collision_free_goal_success', 'goal_completion_rate',
        'no_path', 'over_budget', 'incomplete_path', 'mean_executed_steps', 'mean_source_planned_steps',
        'mean_planning_wall_seconds', 'mean_planning_cpu_seconds',
        'mean_candidate_selection_wall_seconds', 'mean_shared_forecast_wall_seconds']
    with (output/'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for k, entry in grouped.items():
            for method in METHODS:
                for endpoint in ('physical', 'source'):
                    metrics = entry['methods'][method][endpoint]
                    row = {name: metrics.get(name) for name in fields}
                    row.update(configuration_id=k if named is not None else '',
                        grid='x'.join(map(str, entry.get('shape', ()))), horizon=entry.get('horizon'),
                        humans=entry['humans'], method=method, availability='available', scoring=endpoint)
                    row.update(metrics['failure_counts'])
                    writer.writerow(row)
            if named is not None and (k.startswith('table4_') or 'dqn' in entry.get('comparison_methods', [])) and 'dqn' in summary['missing_paper_methods']:
                for endpoint in ('physical', 'source'):
                    writer.writerow({'configuration_id': k, 'grid': 'x'.join(map(str, entry['shape'])),
                        'horizon': entry['horizon'], 'humans': entry['humans'], 'method': 'dqn',
                        'availability': 'unavailable_author_implementation', 'scoring': endpoint, 'trials': 0})
    text = ['# Paper comparison workflow', '',
        '**Synthetic wiring smoke—not paper performance evidence.**' if smoke else 'Paper-configuration comparison; numerical Table 5 reproduction is unverified.', '',
        ('**Available-method study complete; full paper coverage incomplete (DQN unavailable).**'
            if summary['complete'] and summary.get('missing_paper_methods') else
         '**Complete**' if summary['complete'] else '**Incomplete: do not infer a full comparison.**'), '',
        f"Recorded {len(rows)} of {expected} planned paired trials. Baselines: A*, MDP, RRT and MPRL; one new candidate algorithm.", '',
        '## Physical outcomes', '',
        '| Configuration | Method | Mean contacts, all trials | Mean contacts, goal-completed only | Collision-free goal success | Goal completion | Planning wall seconds |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for k, entry in grouped.items():
        for method in METHODS:
            m = entry['methods'][method]['physical']
            text.append(f"| {k} | {names[method]} | {_number(m['mean_conflicts_all_trials'])} | {_number(m['mean_conflicts_goal_completed_only'])} | {_percent(m['collision_free_goal_success'])} | {_percent(m['goal_completion_rate'])} | {_number(m['mean_planning_wall_seconds'],6)} |")
        if named is not None and (k.startswith('table4_') or 'dqn' in entry.get('comparison_methods', [])) and 'dqn' in summary['missing_paper_methods']:
            text.append(f'| {k} | DQN — author implementation unavailable | — | — | — | — | — |')
    text += ['', 'Failed goal completion remains in success denominators. No-path and over-budget methods are not silently skipped, repaired or awarded successful safety results. The CSV and JSON retain each failure category.', '',
        '## Timing scope', ''] + ['- '+line for line in timing]
    text += ['', '## Paired gains against the new algorithm', '',
        'Positive contact reduction means fewer contacts for the new algorithm. Positive success gain means higher collision-free goal success. These estimates include unsuccessful trials, so always inspect goal-completion rates as well.', '',
        '| K | Baseline | Baseline−candidate mean contacts (SE) | Candidate−baseline success (SE) |',
        '|---:|---|---:|---:|']
    for k, entry in grouped.items():
        for baseline, comparison in entry['paired_physical'].items():
            c = comparison['baseline_minus_candidate_mean_conflicts']
            s = comparison['candidate_minus_baseline_success']
            text.append(f"| {k} | {names[baseline]} | {_number(c['mean'])} ({_number(c['standard_error'])}) | {_number(s['mean'])} ({_number(s['standard_error'])}) |")
    text += ['', '## Provenance and limits', '', summary['publication_fidelity'], '',
        'All routes are fixed before the common execution future is generated. Source-evaluator scores are separate CSV/JSON endpoints. This report does not replace unavailable final-paper code or assert that published table values have been reproduced.', '',
        'Full records: [summary](summary.json), [CSV](results.csv), and the run manifest/raw outcomes saved by the workflow.', '']
    if issues:
        text += ['## Incomplete-run issues', ''] + ['- '+issue for issue in issues] + ['']
    (output/'report.md').write_text('\n'.join(text))
    return summary
