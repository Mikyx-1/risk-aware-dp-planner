"""Paired implementation audit, separate from the navigation efficacy study.

Both generators receive the same trained Q table and initial random state.
Scorer comparisons use the same complete, legal repaired candidate set and
forecast array. These measure implementation consequences, not real safety.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from .configurations import resolve_configuration
from .core import derived_seed, isolated_rng, validate_path
from .mprl_repaired import RepairedMultiPathGenerator
from .reference import implementation_hashes, load_definitions
from ._support.accelerated_source import AcceleratedSource
from ._support.forecast_literal import LiteralSourceForecaster


def source_score(path, density, width):
    """Released sum of occupancy marginals plus products of opposite marginals."""
    encoded = [y * width + x for x, y in path]
    return float(sum(density[t, v] for t, v in enumerate(encoded)) +
        sum(density[t, v] * density[t + 1, u]
            for t, (u, v) in enumerate(zip(encoded, encoded[1:]))))


def event_count(path, forecasts):
    """Direct stable-ID count; forecasts are scenario x human x time x xy."""
    if len(path) < 2:
        return 0
    p = np.asarray(path)
    h = forecasts[:, :, :len(p)]
    vertex = (h[:, :, 1:] == p[None, None, 1:]).all(axis=-1)
    reverse = ((h[:, :, 1:] == p[None, None, :-1]).all(axis=-1) &
               (h[:, :, :-1] == p[None, None, 1:]).all(axis=-1))
    return int(np.count_nonzero(vertex | reverse))


def inspect_candidates(candidates, problem):
    valid, invalid = [], []
    mismatch = 0
    for path, metadata in candidates.items():
        if len(metadata.get('actions', ())) != len(path) - 1:
            mismatch += 1
        try:
            validate_path(path, problem)
        except ValueError as error:
            invalid.append(str(error))
        else:
            valid.append(tuple(path))
    return dict(raw_candidates=len(candidates), valid_candidates=len(valid),
                invalid_candidates=len(invalid), action_alignment_errors=mismatch,
                invalid_reasons=invalid), valid


def audit_pair(problem, seed, *, candidates=128, namespace=None):
    namespace = load_definitions() if namespace is None else namespace
    if namespace.get('_repair_audit_accelerated') is not True:
        AcceleratedSource(namespace)
        namespace['_repair_audit_accelerated'] = True
    env = namespace['Env'](problem.start, problem.goal, set(problem.obstacles), problem.shape)
    train_seed = derived_seed(seed, 'shared_training')
    generation_seed = derived_seed(seed, 'shared_generation')
    with isolated_rng(train_seed):
        learner = namespace['MPRLQLearningAgent'](env, list(range(4)), problem.episodes)
        q, _ = learner.q_learning(.7, .9, .7, problem.start, problem.goal)
    output = {'seed': seed, 'training_seed': train_seed, 'generation_seed': generation_seed,
              'q_sha256': hashlib.sha256(repr(q).encode()).hexdigest(), 'variants': {}}
    repaired_paths = []
    valid_pools = {}
    for name, factory in (('released', namespace['MultiPathGenerator']),
                          ('repaired', RepairedMultiPathGenerator)):
        with isolated_rng(generation_seed):
            generator = factory(env, copy.deepcopy(q), problem.start, problem.goal,
                                N=candidates, T=problem.horizon)
            before = time.perf_counter()
            try:
                paths = generator.generate_paths()
            except (KeyError, IndexError, ValueError) as error:
                # Do not count a partial dictionary as an available planner result.
                record = dict(exception=type(error).__name__, message=str(error),
                              raw_candidates=0, valid_candidates=0, invalid_candidates=0,
                              action_alignment_errors=0, invalid_reasons=[])
                paths = {}
            else:
                record, valid = inspect_candidates(paths, problem)
                record['exception'] = None
                if name == 'repaired':
                    repaired_paths = valid
                valid_pools[name] = set(valid)
                record['candidate_pool_sha256'] = hashlib.sha256(repr(sorted(valid)).encode()).hexdigest()
            record['generation_seconds'] = time.perf_counter() - before
            output['variants'][name] = record
    released_pool, repaired_pool = valid_pools.get('released', set()), valid_pools.get('repaired', set())
    output['candidate_pools'] = dict(intersection=len(released_pool & repaired_pool),
        union=len(released_pool | repaired_pool),
        changed=released_pool != repaired_pool)
    model = LiteralSourceForecaster(problem.shape, problem.obstacles,
        problem.human_starts, problem.human_goals, problem.human_factor)
    batch = model.simulate(problem.scenarios, problem.horizon,
                           rng=random.Random(derived_seed(seed, 'shared_forecast')))
    forecasts = np.transpose(batch.coordinates(), (0, 2, 1, 3))
    source_density = batch.source_risk_dense()
    full_density = np.stack([np.bincount(batch.cells[:, t].ravel(),
        minlength=problem.shape[0] * problem.shape[1]) / problem.scenarios
        for t in range(problem.horizon + 1)])
    output['scoring'] = dict(candidate_count=len(repaired_paths),
        omitted_final_occupancy=float((full_density[-1] - source_density[-1]).sum()))
    if repaired_paths:
        # Identical deterministic secondary keys isolate the objective itself.
        key = lambda p: (len(p), p)
        original = min(repaired_paths, key=lambda p: (source_score(p, source_density, model.width), *key(p)))
        padded = min(repaired_paths, key=lambda p: (source_score(p, full_density, model.width), *key(p)))
        stable = min(repaired_paths, key=lambda p: (event_count(p, forecasts), *key(p)))
        original_events, stable_events = event_count(original, forecasts), event_count(stable, forecasts)
        output['scoring'].update(
            source_path=list(original), full_padding_source_path=list(padded), stable_path=list(stable),
            source_vs_stable_path_changed=original != stable,
            padding_only_path_changed=original != padded,
            source_choice_empirical_events=original_events / problem.scenarios,
            stable_choice_empirical_events=stable_events / problem.scenarios,
            excess_empirical_events=(original_events - stable_events) / problem.scenarios)
    return output


def summarize(rows):
    output = {'pairs': len(rows), 'variants': {}, 'scoring': {}}
    for name in ('released', 'repaired'):
        records = [row['variants'][name] for row in rows]
        output['variants'][name] = dict(
            exception_pairs=sum(r['exception'] is not None for r in records),
            pairs_with_valid_candidate=sum(r['valid_candidates'] > 0 for r in records),
            raw_candidates=sum(r['raw_candidates'] for r in records),
            valid_candidates=sum(r['valid_candidates'] for r in records),
            invalid_candidates=sum(r['invalid_candidates'] for r in records),
            action_alignment_errors=sum(r['action_alignment_errors'] for r in records))
    scored = [row['scoring'] for row in rows if 'excess_empirical_events' in row['scoring']]
    output['scoring'] = dict(pairs=len(scored),
        source_vs_stable_path_changes=sum(r['source_vs_stable_path_changed'] for r in scored),
        padding_only_path_changes=sum(r['padding_only_path_changed'] for r in scored),
        mean_excess_empirical_events=float(np.mean([r['excess_empirical_events'] for r in scored])) if scored else None,
        positive_excess_pairs=sum(r['excess_empirical_events'] > 0 for r in scored),
        mean_omitted_final_occupancy=float(np.mean([r['omitted_final_occupancy'] for r in scored])) if scored else None)
    output['candidate_pools'] = dict(changed_pairs=sum(row['candidate_pools']['changed'] for row in rows),
        total_intersection=sum(row['candidate_pools']['intersection'] for row in rows),
        total_union=sum(row['candidate_pools']['union'] for row in rows))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--episodes', type=int, default=4000)
    parser.add_argument('--scenarios', type=int, default=256)
    parser.add_argument('--candidates', type=int, default=128)
    parser.add_argument('--seed', type=int, default=202611071)
    parser.add_argument('--output', type=Path, default=Path('manuscript/data/repair_audit'))
    args = parser.parse_args(argv)
    if min(args.rounds, args.episodes, args.scenarios, args.candidates) < 1:
        parser.error('Budgets must be positive')
    names = ('table4_10x10_k1', 'table4_20x20_k1', 'table5_40x40_k10')
    rows = []
    for name in names:
        problem = resolve_configuration(name, vars(args))
        namespace = load_definitions()
        for index in range(args.rounds):
            seed = derived_seed(args.seed, f'{name}:{index}')
            row = audit_pair(problem, seed, candidates=args.candidates, namespace=namespace)
            row['configuration'] = name
            rows.append(row)
            print(f'{name} {index + 1}/{args.rounds}: released={row["variants"]["released"]["valid_candidates"]}, repaired={row["variants"]["repaired"]["valid_candidates"]}', flush=True)
    prefix = args.output
    prefix.parent.mkdir(parents=True, exist_ok=True)
    raw = prefix.with_name(prefix.name + '_trials.jsonl')
    raw.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
    summary = summarize(rows)
    summary['by_configuration'] = {name: summarize([r for r in rows if r['configuration'] == name]) for name in names}
    prefix.with_name(prefix.name + '_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    hashes = implementation_hashes()
    for path in (Path(__file__), Path(__file__).with_name('mprl_repaired.py')):
        hashes[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(protocol='same_q_same_initial_generation_rng_fixed_candidates_scoring_v1',
        configurations=list(names), rounds=args.rounds, episodes=args.episodes,
        scenarios=args.scenarios, candidates=args.candidates, base_seed=args.seed,
        source_sha256=hashes, raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        python=sys.version, numpy=np.__version__, complete=True,
        limitations=['Published maps only; exploratory implementation audit.',
            'Shared initial generator RNG; divergent draw consumption is part of generator change.',
            'Both scorers use identical deterministic cost/length/lexicographic tie breaking.',
            'Scoring uses sequential source-carryover forecasts; no execution efficacy claim.',
            'Generator variants are a bundle of repairs, not individual repair effects.',
            'Original source scorer and corrected empirical event score optimize different objectives.'])
    prefix.with_name(prefix.name + '_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
