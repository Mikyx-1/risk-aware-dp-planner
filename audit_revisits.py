#!/usr/bin/env python3
"""Audit saved revisit experiments without rerunning or trusting their totals.

Usage: python audit_revisits.py [docs/revisit_benchmark.json ...]
With no arguments, inspect existing docs/revisit_*.json files. Checks source
provenance, route feasibility, per-execution outcome arithmetic, paired and
subset invariants, successful full-history references, summaries, companion
JSONL journals, and reproducibility of overlapping cases. This checks recorded
evidence consistency; exhaustive tests and the proof establish optimality.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


class AuditError(ValueError):
    """The artifact does not support one of its recorded claims."""


class Auditor:
    def __init__(self):
        self.checks = 0
        self.seen_results = {}

    def require(self, condition, where, message):
        self.checks += 1
        if not condition:
            raise AuditError(f'{where}: {message}')

    def integer(self, value, where, minimum=0):
        self.require(type(value) is int and value >= minimum, where,
                     f'expected integer >= {minimum}, found {value!r}')
        return value

    def equal(self, actual, expected, where):
        """Compare every derived field, preserving dictionary/list structure."""
        if isinstance(expected, dict):
            self.require(isinstance(actual, dict), where, 'expected a dictionary')
            self.require(actual.keys() == expected.keys(), where,
                         f'field set differs: {actual.keys()} vs {expected.keys()}')
            for key, value in expected.items():
                self.equal(actual[key], value, f'{where}.{key}')
        elif isinstance(expected, list):
            self.require(isinstance(actual, list) and len(actual) == len(expected),
                         where, 'list lengths/types differ')
            for index, value in enumerate(expected):
                self.equal(actual[index], value, f'{where}[{index}]')
        elif isinstance(expected, float):
            self.require(type(actual) in (int, float) and math.isfinite(actual) and
                         math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                         where, f'expected {expected!r}, found {actual!r}')
        else:
            self.require(type(actual) is type(expected) and actual == expected,
                         where, f'expected {expected!r}, found {actual!r}')

    def point(self, point, width, height, where):
        self.require(isinstance(point, (list, tuple)) and len(point) == 2,
                     where, 'expected an (x, y) pair')
        x = self.integer(point[0], f'{where}.x')
        y = self.integer(point[1], f'{where}.y')
        self.require(x < width and y < height, where, 'point lies outside the map')
        return x, y

    def digest(self, value, where):
        self.require(isinstance(value, str) and len(value) == 64 and
                     all(c in '0123456789abcdef' for c in value),
                     where, 'expected lowercase SHA-256 hex digest')

    def case_inputs(self, case, where):
        height = self.integer(case['shape'][0], f'{where}.height', 1)
        width = self.integer(case['shape'][1], f'{where}.width', 1)
        self.require(len(case['shape']) == 2, where, 'shape must have two dimensions')
        blocked = [self.point(p, width, height, f'{where}.obstacle')
                   for p in case['obstacles']]
        self.require(len(blocked) == len(set(blocked)), where, 'duplicate obstacle cells')
        allowed = {(x, y) for y in range(height) for x in range(width)} - set(blocked)
        start = self.point(case['start'], width, height, f'{where}.start')
        goal = self.point(case['goal'], width, height, f'{where}.goal')
        self.require(start in allowed and goal in allowed, where, 'blocked endpoint')
        self.equal(case['traversable_cells'], len(allowed), f'{where}.traversable_cells')
        humans = self.integer(case['humans'], f'{where}.humans')
        self.integer(case['scenarios'], f'{where}.scenarios', 1)
        self.integer(case['executions'], f'{where}.executions', 1)
        slack = self.integer(case['slack'], f'{where}.slack')
        horizon = self.integer(case['horizon'], f'{where}.horizon')
        self.equal(case['human_density'], humans / len(allowed), f'{where}.human_density')
        # An independent BFS checks the distance on which the history bound rests.
        distance, queue = {start: 0}, deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nxt = x + dx, y + dy
                if nxt in allowed and nxt not in distance:
                    distance[nxt] = distance[(x, y)] + 1
                    queue.append(nxt)
        self.require(goal in distance, where, 'goal is unreachable')
        self.equal(case['shortest_distance'], distance[goal], f'{where}.shortest_distance')
        self.equal(horizon, distance[goal] + slack, f'{where}.horizon')
        inputs = {k: v for k, v in case.items()
                  if k not in ('records', 'paired', 'execution_order', 'input_sha256')}
        encoded = json.dumps(inputs, sort_keys=True).encode()
        case_hash = hashlib.sha256(encoded).hexdigest()
        if case['family'] != 'constructed':
            self.equal(case['input_sha256'], case_hash, f'{where}.input_sha256')
            self.require(case['forecast_seed'] != case['execution_seed'], where,
                         'forecast and execution seeds coincide')
            for name in ('human_starts', 'human_goals'):
                points = [self.point(p, width, height, f'{where}.{name}') for p in case[name]]
                self.equal(len(points), humans, f'{where}.{name}.length')
                self.require(all(p in allowed for p in points), where, 'blocked human endpoint')
        else:
            human_path = [self.point(p, width, height, f'{where}.human_path')
                          for p in case['human_path']]
            self.equal(len(human_path), horizon + 1, f'{where}.human_path.length')
            self.require(all(p in allowed for p in human_path), where, 'blocked witness human')
            self.require(all(abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1
                             for a, b in zip(human_path, human_path[1:])),
                         where, 'witness human has a noncardinal jump')
        return allowed, start, goal, width, height, case_hash

    def record(self, case, method, record, geometry, where):
        allowed, start, goal, width, height, case_hash = geometry
        self.equal(record['method'], method, f'{where}.method')
        status = record['status']
        self.require(status in ('ok', 'timeout', 'failed'), where, 'unknown worker status')
        if status != 'ok':
            return False
        path = [self.point(p, width, height, f'{where}.path') for p in record['path']]
        self.require(bool(path), where, 'empty successful route')
        self.require(path[0] == start and path[-1] == goal, where, 'wrong route endpoints')
        self.require(goal not in path[:-1], where, 'route continued after terminal arrival')
        self.require(all(p in allowed for p in path), where, 'route enters an obstacle')
        self.require(all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
                         for a, b in zip(path, path[1:])),
                     where, 'route waits or uses a noncardinal action')
        steps = self.integer(record['steps'], f'{where}.steps')
        self.equal(steps, len(path) - 1, f'{where}.steps')
        self.require(case['shortest_distance'] <= steps <= case['horizon'],
                     where, 'route violates shortest distance or deadline')
        self.require((steps - case['shortest_distance']) % 2 == 0,
                     where, 'route has impossible grid parity')
        repeats = len(path) - len(set(path))
        self.equal(record['path_revisits'], repeats, f'{where}.path_revisits')
        if method in ('no_revisit', 'full_visited'):
            self.equal(repeats, 0, f'{where}.elementarity')
        if method == 'no_revisit':
            self.equal(record['history_vertices'], 2 * (case['slack'] // 2),
                       f'{where}.history_vertices')
        total = self.integer(record['forecast_total_conflicts'], f'{where}.forecast_total_conflicts')
        self.require(total <= case['scenarios'] * case['humans'] * steps,
                     where, 'forecast event count exceeds physical maximum')
        self.equal(record['forecast_expected_conflicts'], total / case['scenarios'],
                   f'{where}.forecast_expected_conflicts')
        events = record['heldout_events']
        self.equal(len(events), case['executions'], f'{where}.heldout_events.length')
        for index, event in enumerate(events):
            self.integer(event, f'{where}.heldout_events[{index}]')
            self.require(event <= case['humans'] * steps, where,
                         'held-out event count exceeds physical maximum')
        self.equal(record['heldout_success_rate'], sum(e == 0 for e in events) / len(events),
                   f'{where}.heldout_success_rate')
        self.equal(record['heldout_mean_events'], sum(events) / len(events),
                   f'{where}.heldout_mean_events')
        for name in ('counts_sha256', 'execution_sha256'):
            self.digest(record[name], f'{where}.{name}')
        for name in ('preprocessing_seconds', 'planner_wall_seconds',
                     'forecast_inclusive_seconds', 'process_wall_seconds', 'dp_seconds'):
            value = record[name]
            self.require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                         f'{where}.{name}', 'invalid elapsed time')
        for name in ('peak_rss_bytes', 'import_peak_rss_bytes', 'incremental_peak_rss_bytes'):
            self.integer(record[name], f'{where}.{name}')
        self.equal(record['incremental_peak_rss_bytes'],
                   max(0, record['peak_rss_bytes'] - record['import_peak_rss_bytes']),
                   f'{where}.incremental_peak_rss_bytes')
        invariant_names = ('path', 'steps', 'forecast_total_conflicts',
                           'forecast_expected_conflicts', 'counts_sha256', 'execution_sha256',
                           'heldout_events', 'path_revisits', 'history_vertices',
                           'states_created', 'compact_states')
        stable = {name: record[name] for name in invariant_names if name in record}
        key = (case_hash, method)
        if key in self.seen_results:
            self.equal(stable, self.seen_results[key], f'{where}.repeated_case')
        else:
            self.seen_results[key] = stable
        return True

    def paired(self, case, where):
        records = case['records']
        self.require('revisits' in records and 'no_revisit' in records,
                     where, 'missing primary comparison method')
        left, right = records['revisits'], records['no_revisit']
        if left['status'] != 'ok' or right['status'] != 'ok':
            self.equal(case['paired'], {'status': 'incomplete'}, f'{where}.paired')
            return False, False
        successful = [r for r in records.values() if r['status'] == 'ok']
        self.require(len({r['counts_sha256'] for r in successful}) == 1, where,
                     'methods received different forecast counts')
        self.require(len({r['execution_sha256'] for r in successful}) == 1, where,
                     'methods received different execution batches')
        gap = right['forecast_total_conflicts'] - left['forecast_total_conflicts']
        self.require(gap >= 0, where, 'restricted optimum beat unrestricted optimum')
        if left['path_revisits'] == 0:
            self.equal(gap, 0, f'{where}.simple_unrestricted_cost')
            self.equal(left['path'], right['path'], f'{where}.simple_unrestricted_tie')
        for a in successful:
            for b in successful:
                if a['path'] == b['path']:
                    self.equal(a['heldout_events'], b['heldout_events'], f'{where}.same_path_outcomes')
        expected = {
            'status': 'ok', 'same_forecasts_and_executions': True,
            'forecast_total_cost_gap': gap,
            'forecast_expected_cost_gap': gap / case['scenarios'],
            'heldout_success_difference': left['heldout_success_rate'] - right['heldout_success_rate'],
            'heldout_mean_event_reduction': right['heldout_mean_events'] - left['heldout_mean_events'],
            'same_path': left['path'] == right['path'],
        }
        full = records.get('full_visited')
        full_exact = full is not None and full['status'] == 'ok'
        if full_exact:
            equality = {key: full[key] == right[key]
                        for key in ('path', 'steps', 'forecast_total_conflicts')}
            self.require(all(equality.values()), where, 'full-history exact reference disagrees')
            expected['full_reference_exact'] = equality
            self.equal(full['heldout_events'], right['heldout_events'],
                       f'{where}.full_reference_outcomes')
        self.equal(case['paired'], expected, f'{where}.paired')
        return True, full_exact

    def report(self, path):
        # Import only the current trusted runner, after source provenance is checked.
        contents = path.read_bytes()
        document = json.loads(contents)
        where = str(path)
        self.equal(document['schema_version'], 1, f'{where}.schema_version')
        files = [ROOT / 'benchmark_revisits.py']
        for suffix in ('*.py', '*.cpp', '*.hpp'):
            files += sorted((ROOT / 'src' / 'risk_aware_dp').glob(suffix))
        hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in files}
        self.equal(document['source_sha256'], hashes, f'{where}.source_sha256')
        cases = document['cases']
        ids = [case['id'] for case in cases]
        self.require(len(ids) == len(set(ids)), where, 'duplicate case identifiers')
        totals = Counter(cases=len(cases), source_files=len(hashes),
                         successful_records=0, failed_or_timed_out_records=0,
                         heldout_event_observations=0, paired_cases=0,
                         full_reference_exact_cases=0, constructed_cases=0)
        for case in cases:
            location = f'{where}:{case["id"]}'
            geometry = self.case_inputs(case, location)
            self.equal(sorted(case['execution_order']), sorted(case['records']),
                       f'{location}.execution_order')
            for method, record in case['records'].items():
                self.require(method in ('revisits', 'no_revisit', 'full_visited'),
                             location, 'unknown method')
                if self.record(case, method, record, geometry, f'{location}.{method}'):
                    totals['successful_records'] += 1
                    totals['heldout_event_observations'] += len(record['heldout_events'])
                else:
                    totals['failed_or_timed_out_records'] += 1
            complete, full = self.paired(case, location)
            totals['paired_cases'] += complete
            totals['full_reference_exact_cases'] += full
            totals['constructed_cases'] += case['family'] == 'constructed'
        from benchmark_revisits import summarize
        bootstrap_replicates = self.integer(document['summary']['bootstrap_replicates'],
                                            f'{where}.bootstrap_replicates', 1)
        recomputed = summarize(cases, bootstraps=bootstrap_replicates)
        self.equal(document['summary'], recomputed, f'{where}.summary')
        journal = path.with_suffix('.jsonl')
        if journal.exists():
            entries = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
            # JSON structural equality suffices here: semantic arithmetic was checked above.
            self.require(entries == cases, str(journal), 'journal differs from final case records')
            totals['journal_cases'] = len(entries)
        return {'artifact': str(path), 'artifact_sha256': hashlib.sha256(contents).hexdigest(),
                **dict(totals)}


def audit_reports(paths):
    """Return auditable totals; raise AuditError on the first discrepancy."""
    auditor = Auditor()
    artifacts = [auditor.report(Path(path)) for path in paths]
    totals = Counter()
    for artifact in artifacts:
        totals.update({k: v for k, v in artifact.items() if type(v) is int})
    totals['source_file_checks'] = totals.pop('source_files', 0)
    return {'status': 'ok', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'artifacts': artifacts, 'totals': dict(totals),
            'invariant_checks': auditor.checks,
            'limitations': 'Consistency/provenance audit; does not regenerate forecasts or establish optimality independently.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path, nargs='*')
    parser.add_argument('--output', type=Path, help='also save this audit as JSON')
    args = parser.parse_args(argv)
    paths = args.artifacts or [p for p in sorted((ROOT / 'docs').glob('revisit_*.json'))
                               if p.name != 'revisit_validation.json']
    if not paths:
        parser.error('no revisit experiment artifacts found')
    try:
        result = audit_reports(paths)
    except (AuditError, OSError, KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
        print(f'Audit failed: {exc}', file=sys.stderr)
        return 1
    rendered = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
