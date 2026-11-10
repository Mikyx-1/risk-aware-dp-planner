#!/usr/bin/env python3
"""Replay released MPRL on the frozen main study's identical shared worlds.

Run ``python manuscript/released_comparison.py run --output PREFIX`` to retain a
new replay. Run ``python manuscript/released_comparison.py generate`` to verify
its frozen evidence and regenerate the primary comparison tables and numbers.
The released generator, SIM, marginal-product scorer and score ties are unchanged;
the shared forecasting/execution RNG protocol is the declared repaired protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

from generate_artifacts import best_values

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
DEFAULT = HERE / 'data/released_comparison'
ORIGINAL = HERE / 'data/paper_repaired_trials.jsonl.gz'
ORIGINAL_MANIFEST = HERE / 'data/paper_repaired_manifest.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def output_path(prefix, suffix):
    return prefix.with_name(prefix.name + suffix)


def tape_bytes(tape):
    stream = io.BytesIO()
    np.savez_compressed(stream, positions_by_id=tape.positions_by_id,
        order=tape.order, human_ids=np.asarray(tape.human_ids, np.int32))
    return stream.getvalue()


def replay_trial(row, problem, namespace, accelerator):
    from comparison_workflow.core import derived_seed, isolated_rng, normalize_result
    from comparison_workflow.engine import _clone_execution_simulator
    from comparison_workflow._support.execution_tapes import capture_tape, score_path

    seed = row['seed']
    before, cpu = time.perf_counter(), time.process_time()
    with isolated_rng(seed):
        # Environment construction is excluded, as in the frozen main study.
        env = namespace['Env'](problem.start, problem.goal, set(problem.obstacles), problem.shape)
        start, start_cpu = time.perf_counter(), time.process_time()
        failure = None
        paths, filtered = {}, []
        try:
            learner = namespace['MPRLQLearningAgent'](env, list(range(4)), problem.episodes)
            q, _ = learner.q_learning(.7, .9, .7, problem.start, problem.goal)
            generator = namespace['MultiPathGenerator'](env, q, problem.start,
                problem.goal, N=2000, T=problem.horizon)
            paths = generator.generate_paths()
            filtered = namespace['SIM'](env, list(map(list, paths)), beta=.2)
        except (KeyError, IndexError, ValueError) as error:
            failure = dict(type=type(error).__name__, message=str(error), stage='generation')
        before_forecast_wall = time.perf_counter() - start
        before_forecast_cpu = time.process_time() - start_cpu
        simulator = namespace['MultiHumanSimulator'](env,
            list(problem.human_starts), list(problem.human_goals),
            n_humans=len(problem.human_starts), steps_per_sim=problem.horizon)
        # Reconstruct the same forecast independently of released draw consumption.
        with isolated_rng(derived_seed(seed, 'common-forecast-v1')):
            forecast_paths = simulator.simulate(num_sims=problem.scenarios)
        forecasts = accelerator.latest_forecast.batch.coordinates().transpose(0, 2, 1, 3)
        forecast_hash = hashlib.sha256(forecasts.tobytes()).hexdigest()
        if forecast_hash != row['forecast_sha256']:
            raise AssertionError(f'Frozen forecast differs for {row["configuration_id"]}:{seed}')
        scoring_start, scoring_cpu = time.perf_counter(), time.process_time()
        raw = None
        if failure is None and filtered:
            calculator = namespace['RiskCalculator'](forecast_paths,
                total_steps=problem.horizon, num_sims=problem.scenarios, show=False)
            raw = namespace['safer_path'](filtered, calculator.calculate_risk(env))
        scoring_wall = time.perf_counter() - scoring_start
        scoring_cpu = time.process_time() - scoring_cpu
        normalized = normalize_result(raw, problem)
        path = normalized.pop('path')
    # Every route above is fixed before the reconstructed execution is generated.
    with isolated_rng(derived_seed(seed, 'common-execution-v1')):
        tape = capture_tape(simulator, problem.horizon,
                            clone_simulator=_clone_execution_simulator)
    reconstructed_tape = hashlib.sha256(tape_bytes(tape)).hexdigest()
    if reconstructed_tape != row['tape_sha256']:
        raise AssertionError(f'Frozen execution differs for {row["configuration_id"]}:{seed}')
    for method, original_path in row['paths'].items():
        actual = score_path(original_path, tape, problem.goal)
        if (actual['source'] != row['results'][method]['source'] or
            actual['corrected_unique_human_steps'] != row['results'][method]['physical']):
            raise AssertionError(f'Frozen outcome changed for {method}:{seed}')
    outcome = score_path(path, tape, problem.goal)
    # Shared forecasting/setup/conversion allocation is copied from the paired
    # main trial. Fresh timings measure only the new released-specific stages.
    allocation = row['results']['candidate']['shared_forecast_wall_seconds']
    return dict(configuration_id=row['configuration_id'], seed=seed,
        humans=len(problem.human_starts), shape=problem.shape, horizon=problem.horizon,
        forecast_sha256=forecast_hash, tape_sha256=reconstructed_tape,
        original_outcomes_verified=True, all_paths_selected_before_execution=True,
        path=path, raw_candidates=len(paths), filtered_candidates=len(filtered),
        failure=failure, result={**normalized,
            'source': outcome['source'], 'physical': outcome['corrected_unique_human_steps'],
            'planning_wall_seconds': before_forecast_wall + scoring_wall + allocation,
            'released_stages_wall_seconds': before_forecast_wall + scoring_wall,
            'released_stages_cpu_seconds': before_forecast_cpu + scoring_cpu,
            'shared_forecast_wall_seconds': allocation},
        execution=dict(positions_by_id=tape.positions_by_id.tolist(),
                       order=tape.order.tolist(), human_ids=list(tape.human_ids)),
        replay_wall_seconds=time.perf_counter() - before,
        replay_cpu_seconds=time.process_time() - cpu)


def run(prefix):
    from comparison_workflow.configurations import resolve_configuration
    from comparison_workflow.reference import implementation_hashes, load_definitions
    from comparison_workflow._support.accelerated_source import AcceleratedSource
    from comparison_workflow._support.forecast_literal import load_kernel
    from comparison_workflow._support.q_learning_literal import load_q_kernel

    names = ('_trials.jsonl.gz', '_manifest.json', '_summary.json')
    if any(output_path(prefix, name).exists() for name in names):
        raise FileExistsError(f'Refusing to overwrite retained replay: {prefix}')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    originals = read_rows(ORIGINAL)
    original_manifest = json.loads(ORIGINAL_MANIFEST.read_text())
    config = original_manifest['config']
    namespace = load_definitions()
    accelerator = AcceleratedSource(namespace)
    load_kernel()
    load_q_kernel()
    source_hashes = implementation_hashes()
    source_hashes[str(Path(__file__).resolve())] = digest(__file__)
    for name in ('core.py', 'engine.py', 'configurations.py'):
        path = ROOT / 'comparison_workflow' / name
        source_hashes[str(path)] = digest(path)
    manifest = dict(status='running', protocol='released_planner_identical_frozen_worlds_v1',
        original_trials_sha256=digest(ORIGINAL),
        original_manifest_sha256=digest(ORIGINAL_MANIFEST),
        source_sha256=source_hashes, python=sys.version, numpy=np.__version__,
        machine=platform.platform(), started_unix=time.time(),
        configurations=config['configurations'], rounds_per_configuration=config['rounds'],
        scenarios=config['scenarios'], episodes=config['episodes'], candidates=config['candidates'],
        planner='Unchanged released generator, SIM and marginal-product score; source-equivalent acceleration',
        world_protocol='independent_rng_source_carryover_v1',
        seed_policy='Original trial seed for released training/generation/scoring; original derived common-forecast-v1 and common-execution-v1 streams',
        timing_scope='Released learner setup, training, generation, SIM and scoring measured in a later sequential batch; original paired shared-forecast/setup/conversion allocation added. Environment construction, imports, compilation and execution excluded.',
        limitations=['Released planner uses the shared evaluation protocol, not its original coupled RNG protocol.',
            'Timing batches differ; use the original DP/MPRL-R measurements for the main speed ratio.',
            'An original execution already existed historically, but replay planner receives only forecasts; study remains retrospective.',
            'Source exceptions and empty pools are recorded as failure without route rescue.'])
    manifest_path = output_path(prefix, '_manifest.json')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    raw_path = output_path(prefix, '_trials.jsonl.gz')
    rows = []
    with gzip.open(raw_path, 'wt') as stream:
        for index, original in enumerate(originals):
            problem = resolve_configuration(original['configuration_id'], config)
            row = replay_trial(original, problem, namespace, accelerator)
            rows.append(row)
            stream.write(json.dumps(row, separators=(',', ':')) + '\n')
            if index % 25 == 0 or index + 1 == len(originals):
                stream.flush()
                print(f'{index + 1}/{len(originals)} {original["configuration_id"]} seed={original["seed"]}', flush=True)
    manifest.update(status='complete', rows=len(rows), finished_unix=time.time(),
                    trials_sha256=digest(raw_path))
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    generate(prefix)


def metrics(records, method):
    result = [r['result'] if method == 'released' else r['results'][method] for r in records]
    return dict(trials=len(result), successes=sum(r['physical']['success'] for r in result),
        success_percent=100 * np.mean([r['physical']['success'] for r in result]),
        completion_percent=100 * np.mean([r['physical']['reached_goal'] for r in result]),
        events_per_trial=float(np.mean([r['physical']['conflicts'] for r in result])),
        planning_wall_seconds=float(np.mean([r['planning_wall_seconds'] for r in result])))


def generate(prefix):
    from comparison_workflow.core import validate_path
    from comparison_workflow.configurations import resolve_configuration
    from comparison_workflow._support.execution_tapes import ExecutionTape, score_path

    manifest = json.loads(output_path(prefix, '_manifest.json').read_text())
    raw_path = output_path(prefix, '_trials.jsonl.gz')
    if manifest['status'] != 'complete' or digest(raw_path) != manifest['trials_sha256']:
        raise AssertionError('Incomplete or changed released comparison evidence')
    if (digest(ORIGINAL) != manifest['original_trials_sha256'] or
        digest(ORIGINAL_MANIFEST) != manifest['original_manifest_sha256']):
        raise AssertionError('Frozen original inputs changed')
    rows, originals = read_rows(raw_path), read_rows(ORIGINAL)
    original_index = {(r['configuration_id'], r['seed']): r for r in originals}
    keys = [(r['configuration_id'], r['seed']) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != set(original_index):
        raise AssertionError('Replay does not cover the identical original trials exactly once')
    counts = Counter(r['configuration_id'] for r in rows)
    if any(counts[n] != manifest['rounds_per_configuration'] for n in manifest['configurations']):
        raise AssertionError('Missing configuration coverage')
    original_config = json.loads(ORIGINAL_MANIFEST.read_text())['config']
    for row in rows:
        original = original_index[row['configuration_id'], row['seed']]
        problem = resolve_configuration(row['configuration_id'], original_config)
        path = validate_path(row['path'], problem, allow_incomplete=True)
        if len(path)-1 > problem.horizon:
            raise AssertionError('Execution route exceeds deadline')
        if row['result']['status'] == 'planned':
            validate_path(path, problem)
        if (row['forecast_sha256'] != original['forecast_sha256'] or
            row['tape_sha256'] != original['tape_sha256'] or
            not row['original_outcomes_verified'] or
            not row['all_paths_selected_before_execution']):
            raise AssertionError('Frozen pairing verification failed')
        tape = ExecutionTape(np.asarray(row['execution']['positions_by_id'], np.int32),
            np.asarray(row['execution']['order'], np.int32), tuple(row['execution']['human_ids']))
        if hashlib.sha256(tape_bytes(tape)).hexdigest() != original['tape_sha256']:
            raise AssertionError('Retained execution tape changed')
        scored = score_path(path, tape, problem.goal)
        if scored['source'] != row['result']['source'] or scored['corrected_unique_human_steps'] != row['result']['physical']:
            raise AssertionError('Released raw-to-summary outcomes disagree')
        for method, original_path in original['paths'].items():
            actual = score_path(original_path, tape, problem.goal)
            if actual['source'] != original['results'][method]['source'] or actual['corrected_unique_human_steps'] != original['results'][method]['physical']:
                raise AssertionError('Retained common tape disagrees with original methods')
        result = row['result']
        if abs(result['planning_wall_seconds'] - result['released_stages_wall_seconds'] - result['shared_forecast_wall_seconds']) > 1e-9:
            raise AssertionError('Planning allocation does not add up')
    names = manifest['configurations']
    summary = dict(trials=len(rows), configurations={}, aggregate={},
        failure_trials=sum(r['failure'] is not None for r in rows),
        no_path_trials=sum(r['result']['status'] == 'no_path' for r in rows),
        status_counts=dict(Counter(r['result']['status'] for r in rows)),
        forecast_hash_matches=len(rows), execution_tape_hash_matches=len(rows),
        original_method_outcomes_verified=len(rows)*5)
    for name in names:
        selected = [r for r in rows if r['configuration_id'] == name]
        frozen = [r for r in originals if r['configuration_id'] == name]
        summary['configurations'][name] = {method: metrics(selected if method == 'released' else frozen, method)
            for method in ('candidate', 'mprl', 'released', 'astar', 'mdp', 'rrt')}
    summary['aggregate'] = {method: metrics(rows if method == 'released' else originals, method)
        for method in ('candidate', 'mprl', 'released', 'astar', 'mdp', 'rrt')}
    output_path(prefix, '_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    generated = HERE / 'generated'
    generated.mkdir(exist_ok=True)
    methods = ('candidate', 'mprl', 'released', 'astar', 'mdp', 'rrt')
    lines = [r'\begin{table*}[t]',
        r'\caption{Navigation outcomes on the published benchmark}',
        r'\label{tab:main}', r'\centering\footnotesize\setlength{\tabcolsep}{6pt}', r'\begin{tabular}{@{}lrrrrrr@{}}',
        r'\toprule', r'Map, $K$ & DP & MPRL-R & Released MPRL & A* & MDP & RRT*\\', r'\midrule']
    for name in names:
        original = next(r for r in originals if r['configuration_id'] == name)
        shape, k = original['configuration']['shape'], original['humans']
        values = summary['configurations'][name]
        successes = best_values([values[m]['success_percent'] for m in methods], '.0f', higher=True)
        events = best_values([values[m]['events_per_trial'] for m in methods], '.2f',
                            eligible=[values[m]['completion_percent'] > 0 for m in methods])
        cells = [f'{success} / {event}' for success, event in zip(successes, events)]
        lines.append(f'${shape[0]}\\times{shape[1]}$, {k} & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}',
        r'\par\smallskip\begin{minipage}{0.98\linewidth}\footnotesize Entries give collision-free goal success (\%) / mean collision events. Bold marks the highest success and lowest event count in each row, including ties. Each row contains 100 paired trials with common forecasts and executions. A*, MDP and RRT* are recovered author implementations; A*/RRT* use static geometry.\end{minipage}',
        r'\end{table*}']
    (generated / 'released_main_table.tex').write_text('\n'.join(lines) + '\n')
    lines = [r'\begin{table}[t]',
        r'\caption{Overall outcomes and allocated planning cost}',
        r'\label{tab:aggregate}', r'\centering\footnotesize\setlength{\tabcolsep}{4.5pt}', r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
        r'Method & Success (\%) & Goal (\%) & Events & Plan (s)\\', r'\midrule']
    aggregate = summary['aggregate']
    columns = [best_values([aggregate[m][key] for m in methods], spec, higher=higher)
               for key, spec, higher in [('success_percent', '.3f', True),
                                        ('completion_percent', '.3f', True),
                                        ('events_per_trial', '.4f', False),
                                        ('planning_wall_seconds', '.5f', False)]]
    for index, label in enumerate(('DP', 'MPRL-R', 'Released MPRL', 'A*', 'MDP', 'RRT*')):
        lines.append(' & '.join([label, *(column[index] for column in columns)]) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}',
        r'\par\smallskip\begin{minipage}{0.98\linewidth}\footnotesize 800 trials per method. Goal denotes completion. Bold marks column best values, including ties. DP and MPRL costs include forecasting; released MPRL uses a later timing batch. Recovered baselines use their method-specific scopes; static A*/RRT* omit human forecasting (Section~\ref{sec:timing}).\end{minipage}',
        r'\end{table}']
    (generated / 'released_aggregate_table.tex').write_text('\n'.join(lines) + '\n')
    released = summary['aggregate']['released']
    macros = {'ReleasedSuccess': f'{released["success_percent"]:.2f}\\%',
        'ReleasedCompletion': f'{released["completion_percent"]:.2f}\\%',
        'ReleasedEvents': f'{released["events_per_trial"]:.3f}',
        'ReleasedTime': f'{released["planning_wall_seconds"]:.3f}',
        'ReleasedFailures': str(summary['failure_trials']),
        'ReleasedNoPaths': str(summary['no_path_trials'])}
    (generated / 'released_numbers.tex').write_text(''.join(
        f'\\newcommand{{\\{key}}}{{{value}}}\n' for key, value in macros.items()))
    print(json.dumps(summary['aggregate'], indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'generate'))
    parser.add_argument('--output', type=Path, default=DEFAULT, help='Evidence filename prefix')
    args = parser.parse_args()
    if args.command == 'run':
        run(args.output.resolve())
    else:
        generate(args.output.resolve())


if __name__ == '__main__':
    main()
