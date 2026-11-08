#!/usr/bin/env python3
"""Finite-support IID population audit of the adaptive stopping certificate.

This audit computes expected costs exactly from a fully specified finite
distribution. Every seed and scheduled look is retained, including checks
after an adaptive policy would have stopped. Those later audit checks do not
count toward the policy's recorded forecasts consumed. This measures empirical
calibration; it does not replace the mathematical simultaneous-band proof.

Run: python audit_adaptive.py --output comparison_runs/adaptive_certificate_audit.json
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from risk_aware_dp.adaptive import (confidence_bounds, gap_certificate,
                                    transition_mask, weighted_plan)
from risk_aware_dp.compact import (CompactCounts, counts_from_encoded,
                                   plan_from_compact_counts, prepare_layout)
from risk_aware_dp.planning import MOVES


def source_hashes():
    paths = ['audit_adaptive.py', 'src/risk_aware_dp/adaptive.py',
             'src/risk_aware_dp/compact.py', 'src/risk_aware_dp/compact_kernel.cpp',
             'src/risk_aware_dp/compact_layout.hpp', 'src/risk_aware_dp/planning.py']
    return {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}


def cases():
    """Small fully specified populations; each support point is a joint world."""
    stationary_strong = np.array([
        [[1]]*3, [[2]]*3,
    ], dtype=np.int32)
    stationary_near = np.array([
        [[1]]*6, [[4]]*6,
    ], dtype=np.int32)
    correlated = np.array([
        [[1, 2], [0, 2], [2, 3], [3, 1], [1, 0], [0, 2], [2, 3]],
        [[3, 1], [1, 0], [0, 2], [2, 3], [3, 1], [1, 0], [0, 2]],
        [[0, 3], [1, 2], [3, 0], [2, 1], [0, 3], [1, 2], [3, 0]],
        [[2, 0], [3, 1], [1, 3], [0, 2], [2, 0], [3, 1], [1, 3]],
    ], dtype=np.int32)
    return [
        dict(name='stationary_2x2_strong_gap', shape=(2, 2), start=(0, 0),
             goal=(1, 1), horizon=2, support=stationary_strong,
             probabilities=(Fraction(4, 5), Fraction(1, 5))),
        dict(name='stationary_2x3_near_tie_with_revisits', shape=(2, 3), start=(0, 0),
             goal=(2, 1), horizon=5, support=stationary_near,
             probabilities=(Fraction(13, 25), Fraction(12, 25))),
        dict(name='correlated_joint_humans_2x2', shape=(2, 2), start=(0, 0),
             goal=(1, 1), horizon=6, support=correlated,
             probabilities=(Fraction(1, 4),)*4),
    ]


def enumerate_paths(layout):
    """Independent walk enumeration, ending at the first visit to the goal."""
    source = (layout.source % layout.width, layout.source // layout.width)
    target = (layout.target % layout.width, layout.target // layout.width)
    paths = []

    def extend(path):
        if path[-1] == target:
            paths.append(path)
        elif len(path)-1 < layout.horizon:
            x, y = path[-1]
            for dx, dy in MOVES[:4]:
                nx, ny = x+dx, y+dy
                if (0 <= nx < layout.width and 0 <= ny < layout.height
                        and layout.allowed[ny*layout.width+nx]):
                    extend(path+[(nx, ny)])

    extend([source])
    return paths


def path_edges(layout, path):
    return [(layout.index(t, b[1]*layout.width+b[0]),
             MOVES[:4].index((b[0]-a[0], b[1]-a[1])))
            for t, (a, b) in enumerate(zip(path, path[1:]), 1)]


def direct_support_events(path, support, width):
    """Evaluate stable-human vertex OR head-on events without histograms."""
    result = []
    for scenario in support:
        count = 0
        for t, (a, b) in enumerate(zip(path, path[1:]), 1):
            old_robot, after_robot = a[1]*width+a[0], b[1]*width+b[0]
            for old_human, after_human in zip(scenario[t-1], scenario[t]):
                count += int(after_human == after_robot or
                             (old_human == after_robot and after_human == old_robot))
        result.append(count)
    return result


def prepare_case(case):
    layout = prepare_layout(case['shape'], case['start'], case['goal'],
                            horizon=case['horizon'])
    support = case['support']
    probabilities = case['probabilities']
    if sum(probabilities) != 1 or any(p <= 0 for p in probabilities):
        raise ValueError('Support probabilities must be strictly positive and sum to one')
    histograms = [counts_from_encoded(scenario[None], layout) for scenario in support]
    vertex = np.stack([h.vertex for h in histograms])
    edge = np.stack([h.reverse_edge for h in histograms])
    transition = vertex[:, :, None]+edge
    q = transition*transition
    mean = np.tensordot(np.array([float(p) for p in probabilities]), transition, axes=1)
    paths = enumerate_paths(layout)
    exact_costs = {}
    for path in paths:
        direct = direct_support_events(path, support, layout.width)
        exact = sum((p*cost for p, cost in zip(probabilities, direct)), Fraction())
        from_histogram = math.fsum(float(mean[e]) for e in path_edges(layout, path))
        if not math.isclose(from_histogram, float(exact), rel_tol=0, abs_tol=1e-12):
            raise AssertionError('Population histogram objective disagrees with direct events')
        exact_costs[tuple(path)] = exact
    optimum = min(exact_costs.values())
    dp_path, dp_value = weighted_plan(layout, mean)
    if exact_costs[tuple(dp_path)] != optimum or not math.isclose(
            dp_value, float(optimum), rel_tol=0, abs_tol=1e-12):
        raise AssertionError('Population DP differs from exhaustive exact rational optimization')
    summary = dict(name=case['name'], shape=list(case['shape']),
                   start=list(case['start']), goal=list(case['goal']),
                   horizon=case['horizon'], humans=int(support.shape[-1]),
                   support=support.tolist(), probabilities=[str(p) for p in probabilities],
                   feasible_terminal_routes=len(paths),
                   routes_with_spatial_revisit=sum(len(set(p)) < len(p) for p in paths),
                   exact_optimal_cost=str(optimum), population_dp_path=dp_path,
                   exact_largest_route_regret=str(max(exact_costs.values())-optimum),
                   population_dp_matches_exhaustive_rational_cost=True,
                   every_route_histogram_matches_direct_events=True,
                   transition_count=int(transition_mask(layout).sum()))
    return dict(layout=layout, vertex=vertex, edge=edge, q=q, mean=mean,
                exact_costs=exact_costs, optimum=optimum, summary=summary)


def geometric_schedule(minimum, maximum):
    if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum:
        raise ValueError('Require integer 1 <= minimum <= maximum')
    result = [minimum]
    while result[-1] < maximum:
        result.append(min(2*result[-1], maximum))
    return result


def audit_case(case, *, seeds, minimum, maximum, epsilons, delta, base_seed, case_index):
    prepared = prepare_case(case)
    layout, mean = prepared['layout'], prepared['mean']
    mask = transition_mask(layout)
    schedule = geometric_schedule(minimum, maximum)
    probabilities = np.array([float(p) for p in case['probabilities']])
    records = []
    for seed in range(seeds):
        rng = np.random.default_rng(np.random.SeedSequence([base_seed, case_index, seed]))
        counts = CompactCounts(np.zeros(layout.n_states, dtype=np.int64),
                               np.zeros((layout.n_states, 4), dtype=np.int64),
                               0, layout, 0.0)
        q = np.zeros((layout.n_states, 4), dtype=np.int64)
        history = []
        for n in schedule:
            multiplicities = rng.multinomial(n-counts.n_scenarios, probabilities)
            counts.vertex += np.tensordot(multiplicities, prepared['vertex'], axes=1)
            counts.reverse_edge += np.tensordot(multiplicities, prepared['edge'], axes=1)
            q += np.tensordot(multiplicities, prepared['q'], axes=1)
            counts.n_scenarios = n
            selected = plan_from_compact_counts(counts)
            path = selected['path']
            exact_cost = prepared['exact_costs'][tuple(path)]
            regret = float(exact_cost-prepared['optimum'])
            lower, upper = confidence_bounds(counts, q, case['support'].shape[-1],
                                              delta=delta, looks=len(schedule), mask=mask)
            certificate = gap_certificate(layout, path, lower, upper)
            covered = bool(np.all(lower[mask] <= mean[mask]+1e-12) and
                           np.all(mean[mask] <= upper[mask]+1e-12))
            history.append(dict(scenarios=n, path=path,
                                empirical_cost=selected['forecast_expected_conflicts'],
                                exact_population_cost=str(exact_cost), true_regret=regret,
                                certificate_gap=certificate['certificate_gap'],
                                uncancelled_gap=certificate['uncancelled_gap'],
                                simultaneous_edge_bands_cover_population=covered,
                                gap_covers_true_regret=bool(certificate['certificate_gap']+1e-12 >= regret)))
        outcomes = []
        for epsilon in epsilons:
            stop = next((look for look in history if look['certificate_gap'] <= epsilon),
                        history[-1])
            certified = bool(stop['certificate_gap'] <= epsilon)
            outcomes.append(dict(epsilon=epsilon, scenarios_consumed=stop['scenarios'],
                                 certified=certified,
                                 stop_reason='certified' if certified else 'budget_exhausted',
                                 true_regret=stop['true_regret'],
                                 certificate_gap=stop['certificate_gap'],
                                 false_certification=bool(certified and stop['true_regret'] > epsilon+1e-12)))
        records.append(dict(seed_index=seed, checks=history, outcomes=outcomes))
    profiles = []
    for index, epsilon in enumerate(epsilons):
        outcomes = [record['outcomes'][index] for record in records]
        false_count = sum(outcome['false_certification'] for outcome in outcomes)
        profiles.append(dict(epsilon=epsilon, seeds=seeds,
                             certified=sum(outcome['certified'] for outcome in outcomes),
                             certified_before_cap=sum(outcome['certified'] and outcome['scenarios_consumed'] < maximum
                                                      for outcome in outcomes),
                             false_certifications=false_count,
                             false_certification_rate=false_count/seeds,
                             one_sided_95pct_false_rate_upper_if_zero=(1-.05**(1/seeds)) if false_count == 0 else None,
                             mean_scenarios_consumed=float(np.mean([o['scenarios_consumed'] for o in outcomes])),
                             mean_true_regret=float(np.mean([o['true_regret'] for o in outcomes])),
                             max_true_regret=max(o['true_regret'] for o in outcomes)))
    result = prepared['summary']
    result.update(profiles=profiles, records=records,
                  total_scheduled_checks=seeds*len(schedule),
                  seeds_with_any_band_failure=sum(any(not c['simultaneous_edge_bands_cover_population']
                                                      for c in record['checks']) for record in records),
                  checks_with_gap_undercoverage=sum(not c['gap_covers_true_regret']
                                                    for record in records for c in record['checks']),
                  nonoptimal_empirical_route_checks=sum(c['true_regret'] > 0
                                                       for record in records for c in record['checks']),
                  empirical_route_checks_above_smallest_tolerance=sum(c['true_regret'] > min(epsilons)+1e-12
                                                                     for record in records for c in record['checks']))
    return result


def run_audit(*, seeds=200, minimum=32, maximum=4096, epsilons=(.01, .05, .1, .25),
              delta=.05, base_seed=20261108):
    if type(seeds) is not int or seeds < 1:
        raise ValueError('seeds must be a positive integer')
    geometric_schedule(minimum, maximum)
    if not 0 < delta < 1 or not all(math.isfinite(e) and e >= 0 for e in epsilons) or not epsilons:
        raise ValueError('Require 0 < delta < 1 and nonempty nonnegative finite tolerances')
    before = source_hashes()
    results = [audit_case(case, seeds=seeds, minimum=minimum, maximum=maximum,
                          epsilons=epsilons, delta=delta, base_seed=base_seed, case_index=i)
               for i, case in enumerate(cases())]
    if source_hashes() != before:
        raise RuntimeError('Audited source changed during the run; rerun against stable sources')
    has_early = any(p['certified_before_cap'] > 0 for case in results for p in case['profiles'])
    has_wrong = any(case['nonoptimal_empirical_route_checks'] > 0 for case in results)
    has_above = any(case['empirical_route_checks_above_smallest_tolerance'] > 0 for case in results)
    return dict(schema='adaptive_finite_support_population_audit_v1',
                protocol='iid_joint_finite_support_worlds',
                scope='Synthetic exact finite populations; calibration evidence, not a proof or native motion-model benchmark',
                design=dict(seeds_per_case=seeds, min_scenarios=minimum, max_scenarios=maximum,
                            epsilons=list(epsilons), delta=delta, base_seed=base_seed,
                            checkpoint_schedule=geometric_schedule(minimum, maximum),
                            all_scheduled_checks_retained=True,
                            checks_after_policy_stop_are_audit_only=True,
                            no_seeds_or_outcomes_filtered=True),
                environment=dict(python=platform.python_version(), numpy=np.__version__),
                source_sha256=before, cases=results,
                summary=dict(case_seed_runs=seeds*len(results),
                             case_seed_tolerance_policy_outcomes=seeds*len(results)*len(epsilons),
                             scheduled_checks=sum(c['total_scheduled_checks'] for c in results),
                             false_certifications=sum(p['false_certifications'] for c in results for p in c['profiles']),
                             seeds_with_any_band_failure=sum(c['seeds_with_any_band_failure'] for c in results),
                             checks_with_gap_undercoverage=sum(c['checks_with_gap_undercoverage'] for c in results),
                             nonoptimal_empirical_route_checks=sum(c['nonoptimal_empirical_route_checks'] for c in results),
                             empirical_route_checks_above_smallest_tolerance=sum(c['empirical_route_checks_above_smallest_tolerance']
                                                                                 for c in results),
                             has_early_certifications=has_early,
                             has_nonoptimal_empirical_route_checks=has_wrong,
                             has_empirical_routes_above_smallest_tolerance=has_above,
                             statistically_nonvacuous=has_early and has_above))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=200)
    parser.add_argument('--min-scenarios', type=int, default=32)
    parser.add_argument('--max-scenarios', type=int, default=4096)
    parser.add_argument('--epsilons', default='.01,.05,.1,.25')
    parser.add_argument('--delta', type=float, default=.05)
    parser.add_argument('--base-seed', type=int, default=20261108)
    parser.add_argument('--output', type=Path, default=ROOT/'comparison_runs/adaptive_certificate_audit.json')
    args = parser.parse_args()
    result = run_audit(seeds=args.seeds, minimum=args.min_scenarios,
                       maximum=args.max_scenarios,
                       epsilons=tuple(float(e) for e in args.epsilons.split(',')),
                       delta=args.delta, base_seed=args.base_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output), **result['summary']), indent=2))


if __name__ == '__main__':
    main()
