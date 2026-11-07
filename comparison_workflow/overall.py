"""Versioned overall scores for paired planner comparisons.

Utilities are computed within each configuration, then configuration scores
are averaged equally. Geometry, raw trial outcomes and timing provenance stay
separate from the scoring policy; this module never reads benchmark sources.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
import math
import numbers
import statistics
from types import MappingProxyType
from typing import Mapping


METRIC_VERSION = 'weighted-geometric-v1'
CRITERIA = ('safe_success', 'completion', 'collision_avoidance',
            'path_efficiency', 'planning_efficiency')
DEFAULT_WEIGHTS = MappingProxyType(dict(safe_success=.50, completion=.15,
    collision_avoidance=.25, path_efficiency=.09, planning_efficiency=.01))


def _finite(value, label, *, minimum=0., maximum=None):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'Invalid {label}') from error
    if (not math.isfinite(value) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ValueError(f'Invalid {label}')
    return value


def _steps(value, label):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError(f'{label} must be a nonnegative integer')
    return int(value)


@dataclass(frozen=True)
class ScoreSettings:
    """An immutable scoring policy, shared by every method in a comparison."""

    weights: Mapping[str, float] | None = None
    planning_budget_seconds: float = .1
    metric_version: str = field(default=METRIC_VERSION, init=False)

    def __post_init__(self):
        weights = dict(DEFAULT_WEIGHTS if self.weights is None else self.weights)
        if set(weights) != set(CRITERIA):
            raise ValueError('Score weights must name exactly the five criteria')
        weights = {name: _finite(weights[name], f'weight for {name}') for name in CRITERIA}
        if any(value <= 0 for value in weights.values()) or not math.isclose(
                sum(weights.values()), 1., rel_tol=0., abs_tol=1e-9):
            raise ValueError('Score weights must be positive and sum to one')
        budget = _finite(self.planning_budget_seconds, 'planning budget')
        if budget <= 0:
            raise ValueError('Planning budget must be positive')
        object.__setattr__(self, 'weights', MappingProxyType(weights))
        object.__setattr__(self, 'planning_budget_seconds', budget)

    @classmethod
    def from_config(cls, config):
        """Read the same policy keys used by the CLI, engine and CSV exporter."""
        return cls(weights=config.get('score_weights'),
                   planning_budget_seconds=config.get('planning_budget_seconds', .1))

    @property
    def weights_json(self):
        return json.dumps(dict(self.weights), sort_keys=True, separators=(',', ':'))

    def to_dict(self):
        return {'metric_version': self.metric_version, 'weights': dict(self.weights),
                'planning_budget_seconds': self.planning_budget_seconds}


def geometric_score(utilities, settings=None):
    """Combine five bounded utilities into a score from zero to 100."""
    settings = ScoreSettings() if settings is None else settings
    if set(utilities) != set(CRITERIA):
        raise ValueError('Utilities must name exactly the five criteria')
    utilities = {name: _finite(utilities[name], f'utility {name}', maximum=1.)
                 for name in CRITERIA}
    if any(value == 0 for value in utilities.values()):
        return 0.
    return 100. * math.exp(sum(settings.weights[name] * math.log(utilities[name])
                              for name in CRITERIA))


def shortest_path_steps(problem):
    """Find the static obstacle-aware four-neighbor shortest route using BFS."""
    allowed = problem.allowed_states
    if problem.start not in allowed or problem.goal not in allowed:
        raise ValueError('Robot endpoints must be traversable')
    pending = deque([(problem.start, 0)])
    seen = {problem.start}
    while pending:
        (x, y), distance = pending.popleft()
        if (x, y) == problem.goal:
            return distance
        for point in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            if point in allowed and point not in seen:
                seen.add(point)
                pending.append((point, distance+1))
    raise ValueError('Robot goal is unreachable')


def score_components(*, safe_success, completion, mean_physical_events,
                     mean_completed_path_steps, shortest_path_steps,
                     mean_planning_time_s, settings=None):
    """Normalize configuration-level measurements and apply one scoring policy.

    Rates are fractions. Completed-route length must come from goal-completed
    trials; an all-trial path mean would give failed routes undeserved credit.
    This also supports rescoring exported components without replaying trials.
    """
    settings = ScoreSettings() if settings is None else settings
    shortest_path_steps = _steps(shortest_path_steps, 'Shortest-path steps')
    safe_success = _finite(safe_success, 'safe success', maximum=1.)
    completion = _finite(completion, 'completion', maximum=1.)
    if safe_success > completion:
        raise ValueError('Safe success cannot exceed completion')
    contacts = _finite(mean_physical_events, 'mean physical collision count')
    seconds = _finite(mean_planning_time_s, 'mean planning time')
    if completion == 0:
        if mean_completed_path_steps is not None:
            raise ValueError('Completed-path mean must be absent when no route completes')
        length, efficiency = None, 0.
    else:
        length = _finite(mean_completed_path_steps, 'mean completed path steps')
        if length < shortest_path_steps:
            raise ValueError('Completed route is shorter than the shortest path')
        efficiency = 1. if length == 0 else shortest_path_steps / length
    utilities = {'safe_success': safe_success, 'completion': completion,
                 'collision_avoidance': 1. / (1. + contacts),
                 'path_efficiency': efficiency,
                 'planning_efficiency': 1. / (1. + seconds / settings.planning_budget_seconds)}
    return {**utilities, 'shortest_path_steps': int(shortest_path_steps),
            'mean_completed_path_steps': length,
            'overall_score': geometric_score(utilities, settings)}


def score_configuration(results, shortest_path_steps, settings=None):
    """Score one method's raw physical outcomes within one configuration.

    A failed route stays in success/completion denominators. Path efficiency
    uses only routes that reached the goal, avoiding credit for not moving.
    Planning cost includes the caller's recorded forecasting allocation.
    """
    shortest_path_steps = _steps(shortest_path_steps, 'Shortest-path steps')
    results = list(results)
    if not results:
        raise ValueError('Cannot score a configuration without trial results')
    successes, goals, contacts, timings, completed_steps = [], [], [], [], []
    for result in results:
        physical = result['physical']
        success, goal = physical['success'], physical['reached_goal']
        if success not in (0, 1) or goal not in (0, 1):
            raise ValueError('Success and completion must be boolean outcomes')
        contact = _finite(physical['conflicts'], 'physical collision count')
        if bool(success) != (bool(goal) and contact == 0):
            raise ValueError('Safe success disagrees with collisions and completion')
        steps = _steps(result['path_steps'], 'Executed path steps')
        if goal:
            if steps < shortest_path_steps:
                raise ValueError('Completed route is shorter than the shortest path')
            completed_steps.append(int(steps))
        successes.append(int(bool(success)))
        goals.append(int(bool(goal)))
        contacts.append(contact)
        timings.append(_finite(result['planning_wall_seconds'], 'planning time'))
    return score_components(safe_success=statistics.mean(successes),
        completion=statistics.mean(goals), mean_physical_events=statistics.mean(contacts),
        mean_completed_path_steps=statistics.mean(completed_steps) if completed_steps else None,
        shortest_path_steps=shortest_path_steps, mean_planning_time_s=statistics.mean(timings),
        settings=settings)


def _record_settings(record):
    """Parse explicit profile metadata in either in-memory or CSV records."""
    try:
        version = record['metric_version']
        weights = record['score_weights_json']
        weights = json.loads(weights) if isinstance(weights, str) else weights
        settings = ScoreSettings(weights=weights,
                                 planning_budget_seconds=record['planning_budget_seconds'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Missing or invalid scoring profile metadata') from error
    if version != METRIC_VERSION:
        raise ValueError(f'Unsupported metric version: {version!r}')
    return settings


def summarize_methods(records, settings=None):
    """Average configuration scores equally with explicit missing-data labels.

    Unavailable methods remain unranked. Complete available methods must cover
    the same configurations; incomplete outcomes and missing geometry leave a
    method's overall score blank. Diagnostic and cached timing labels survive
    aggregation, so a numerical score cannot masquerade as isolated timing.
    """
    records = list(records)
    if not records:
        return []
    settings = _record_settings(records[0]) if settings is None else settings
    grouped = defaultdict(list)
    identities = set()
    for record in records:
        identity = record['configuration_id'], record['method']
        if identity in identities:
            raise ValueError('Duplicate method/configuration score')
        identities.add(identity)
        if _record_settings(record).to_dict() != settings.to_dict():
            raise ValueError('Cannot summarize mixed scoring profiles')
        grouped[record['method']].append(record)
    available_configs = []
    for method, rows in grouped.items():
        availability = {row['availability'] == 'available' for row in rows}
        if len(availability) != 1:
            raise ValueError(f'Method availability differs across configurations: {method}')
        if True in availability:
            available_configs.append({row['configuration_id'] for row in rows})
    if available_configs and any(names != available_configs[0] for names in available_configs[1:]):
        raise ValueError('Available methods must cover identical configurations')
    summary = []
    for method, rows in grouped.items():
        scores, labels = [], set()
        available = rows[0]['availability'] == 'available'
        for row in rows:
            if not available:
                continue
            label = row.get('overall_score_status') or 'incomplete'
            value = row.get('overall_score')
            value = None if value in (None, '') else _finite(value, 'overall score', maximum=100.)
            complete = (row.get('status') == 'complete' and row.get('study_status') == 'complete'
                        and int(row['requested_trials']) > 0
                        and int(row['completed_trials']) == int(row['requested_trials'])
                        and label not in ('incomplete', 'unavailable', 'geometry_unavailable'))
            if not complete:
                labels.add(label if label in ('incomplete', 'unavailable', 'geometry_unavailable')
                           else 'incomplete')
            elif value is None:
                labels.add(label if label != 'complete' else 'incomplete')
            else:
                scores.append(value)
                if label != 'complete':
                    labels.add(label)
        if not available:
            status = 'unavailable'
        elif len(scores) != len(rows):
            status = '+'.join(sorted(labels)) or 'incomplete'
        else:
            status = '+'.join(sorted(labels)) or 'complete'
        score = statistics.mean(scores) if available and len(scores) == len(rows) else None
        summary.append({'rank': None, 'method': method, 'overall_score': score,
                        'configurations': len(rows), 'scored_configurations': len(scores),
                        'overall_score_status': status, 'metric_version': settings.metric_version,
                        'score_weights_json': settings.weights_json,
                        'planning_budget_seconds': settings.planning_budget_seconds})
    summary.sort(key=lambda row: (row['overall_score'] is None,
                                 -(row['overall_score'] or 0.), row['method']))
    for rank, row in enumerate((row for row in summary if row['overall_score'] is not None), 1):
        row['rank'] = rank
    return summary
