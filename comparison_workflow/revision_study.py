"""Exploratory review-response study; no changes to the reproduction protocol.

Run sequentially: python -m comparison_workflow.revision_study --rounds 20
The fixed design uses new procedural map families, independent fully reset
forecast/execution worlds, and paired scene-cluster uncertainty intervals.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

from .core import Problem, derived_seed, isolated_rng, prepare_default_planner
from ._support.forecast_fast import FastJointHumanForecaster

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from risk_aware_dp import time_expanded_plan
from risk_aware_dp.planning import direct_events, forecast_counts

METHODS = ("dp", "dijkstra", "mprl_reset", "pool_count", "unfiltered_count")
FAMILIES = ("rooms", "slalom", "blocks")


def distances(allowed, goal):
    result, queue = {goal: 0}, deque([goal])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            p = (x + dx, y + dy)
            if p in allowed and p not in result:
                result[p] = result[(x, y)] + 1
                queue.append(p)
    return result


def scene(family, side, density, seed):
    """Generate geometry before any outcome is observed; all maps connected."""
    rng = random.Random(seed)
    obstacles = set()
    if family == "rooms":
        # Intersecting partitions with two independently located doors each.
        doors_x = {rng.randrange(0, side//2), rng.randrange(side//2+1, side)}
        doors_y = {rng.randrange(0, side//2), rng.randrange(side//2+1, side)}
        obstacles.update((side // 2, y) for y in range(side) if y not in doors_y)
        obstacles.update((x, side // 2) for x in range(side) if x not in doors_x)
    elif family == "slalom":
        for i, x in enumerate(range(3, side - 1, 4)):
            gap = rng.randrange(1, max(2, side // 3))
            if i % 2:
                gap = side - 1 - gap
            obstacles.update((x, y) for y in range(side) if abs(y-gap) > 1)
    elif family == "blocks":
        for y in range(2, side - 2, 4):
            for x in range(2, side - 2, 4):
                if rng.random() < .8:
                    obstacles.update((x + dx, y + dy) for dx in (0, 1) for dy in (0, 1))
    else:
        raise ValueError(f"Unknown family: {family}")
    allowed = {(x, y) for y in range(side) for x in range(side)} - obstacles
    # Opposite sides, varying rows, with no outcome-based task rejection.
    start = rng.choice(sorted(p for p in allowed if p[0] == 0))
    goal = rng.choice(sorted(p for p in allowed if p[0] == side-1))
    reachable = distances(allowed, goal)
    if start not in reachable or len(reachable) != len(allowed):
        raise AssertionError("Procedural map construction must be fully connected")
    available = sorted(allowed - {start, goal})
    humans = max(1, round(density * len(allowed)))
    human_starts = tuple(rng.sample(available, humans))
    human_goals = tuple(rng.sample(available, humans))
    return dict(shape=(side, side), obstacles=frozenset(obstacles), start=start,
                goal=goal, human_starts=human_starts, human_goals=human_goals), reachable[start]


def reset_worlds(problem, count, seed, factor=.1):
    """New model, default back=-1/order=identity in EVERY scenario, every call."""
    before = time.perf_counter()
    model = FastJointHumanForecaster(problem.shape, problem.obstacles,
        problem.human_starts, problem.human_goals, factor=factor)
    batch = model.simulate(count, problem.horizon, seed=seed)
    coords = batch.coordinates().transpose(0, 2, 1, 3)
    return coords, time.perf_counter() - before


def mprl_pool(problem, seed, candidates=256):
    """Actual source Q learner + repaired generator and SIM; no forecast state."""
    from .reference import load_definitions
    from ._support.accelerated_source import AcceleratedSource
    from .mprl_repaired import RepairedMultiPathGenerator
    from ._support.sim_fast import geometric_filter
    namespace = load_definitions()
    AcceleratedSource(namespace)
    with isolated_rng(seed):
        before = time.perf_counter()
        env = namespace['Env'](problem.start, problem.goal, set(problem.obstacles), problem.shape)
        agent = namespace['MPRLQLearningAgent'](env,
            actions=list(range(env.n_actions)), n_episodes=problem.episodes)
        q, _ = agent.q_learning(.7, .9, .7, problem.start, problem.goal)
        generator = RepairedMultiPathGenerator(env, q, problem.start, problem.goal,
                                               N=candidates, T=problem.horizon)
        raw = [list(p) for p in generator.generate_paths()]
        filtered = geometric_filter(env, raw, beta=.2, repaired=True)
        seconds = time.perf_counter() - before
    return raw, filtered, seconds, generator.diagnostics


def path_count(path, counts):
    if not path:
        return None
    actions = {(0, -1): 0, (0, 1): 1, (-1, 0): 2, (1, 0): 3}
    total = 0
    for t, (a, b) in enumerate(zip(path, path[1:]), 1):
        action = actions[(b[0]-a[0], b[1]-a[1])]
        total += int(counts.vertex[t, b[1]*counts.width+b[0]])
        total += int(counts.reverse_edge[t, a[1]*counts.width+a[0], action])
    return total


def source_score(path, counts):
    """Released safer_path formula on COMPLETE reset occupancy, including t=0.

    It deliberately retains the product of occupancy marginals. The source's
    final-goal padding defect is audited separately rather than introduced into
    an otherwise fully reset experiment.
    """
    cells = [p[1]*counts.width+p[0] for p in path]
    result = 0.
    for t, cell in enumerate(cells):
        result += int(counts.vertex[t, cell])/counts.n_scenarios
        if t+1 < len(cells):
            result += (int(counts.vertex[t, cells[t+1]])/counts.n_scenarios *
                       int(counts.vertex[t+1, cell])/counts.n_scenarios)
    return result


def choose(pool, counts, *, source=False, seed=0):
    if not pool:
        return None
    scores = [source_score(p, counts) if source else path_count(p, counts) for p in pool]
    best = min(scores)
    ties = [i for i, score in enumerate(scores) if score == best]
    return pool[random.Random(seed).choice(ties)]


def outcomes(path, problem, execution):
    complete = bool(path and path[-1] == problem.goal and len(path)-1 <= problem.horizon)
    if not complete:
        return dict(completion=0., collision_free_success=0., events=0.,
                    execution_event_counts=[0] * len(execution), steps=None)
    events = direct_events(path, execution)
    return dict(completion=1., collision_free_success=float(np.mean(events == 0)),
                events=float(np.mean(events)), execution_event_counts=events.tolist(),
                steps=len(path)-1)


def problem_json(problem):
    result = asdict(problem)
    result['obstacles'] = sorted(problem.obstacles)
    return result


def paused_execution(execution, seed, probability=.25):
    """Unmodeled joint pauses time-change legal joint paths without new moves."""
    rng = np.random.default_rng(seed)
    advance = rng.random((len(execution), execution.shape[2]-1)) >= probability
    index = np.concatenate((np.zeros((len(execution), 1), dtype=int),
                            np.cumsum(advance, axis=1)), axis=1)
    return np.take_along_axis(execution, index[:, None, :, None], axis=2)


def memory_measure(problem, forecasts):
    """Absolute fresh-process peak RSS includes interpreter/common input/native."""
    with tempfile.TemporaryDirectory(prefix='revision_memory_') as folder:
        payload = Path(folder)/'input.npz'
        np.savez(payload, forecasts=forecasts, problem=json.dumps(problem_json(problem)))
        result = {}
        for method in ('dp', 'dijkstra'):
            completed = subprocess.run([sys.executable, '-m',
                'comparison_workflow.revision_study', '--memory-worker', method,
                '--payload', str(payload)], cwd=ROOT, check=True, capture_output=True, text=True)
            result[method] = json.loads(completed.stdout)
        return result


def memory_worker(method, payload):
    with np.load(payload) as inputs:
        problem = Problem(**json.loads(str(inputs['problem'])))
        forecasts = inputs['forecasts']
    prepare_default_planner()
    def process_high_water_kib():
        # ru_maxrss retains the pre-exec launch parent's RSS on Linux. VmHWM
        # starts afresh at exec, so it measures this selector process itself.
        status = Path('/proc/self/status').read_text().splitlines()
        return int(next(line.split()[1] for line in status if line.startswith('VmHWM:')))
    before = process_high_water_kib()
    if method == 'dp':
        result = time_expanded_plan(forecasts, problem.start, problem.goal, problem.shape,
            problem.allowed_states, horizon=problem.horizon)
    else:
        from .exact_reference import solve
        result = solve(problem, forecasts)
    peak = process_high_water_kib()
    print(json.dumps(dict(peak_rss_kib=peak, pre_call_peak_rss_kib=before,
        resource_ru_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        forecast_input_bytes=forecasts.nbytes, objective=result['forecast_total_conflicts'])))


def bootstrap(rows, field, left='dp', right='mprl_reset', *, factor='0.1', n=3000):
    """Paired scene-cluster percentile bootstrap; sweeps remain in clusters."""
    groups = defaultdict(list)
    strata = {}
    for row in rows:
        groups[row['cluster']].append(row['outcomes'][factor][left][field] -
                                      row['outcomes'][factor][right][field])
        strata[row['cluster']] = (row['family'], row['side'], row['density'])
    differences = np.asarray([np.mean(values) for values in groups.values()])
    if not len(differences):
        return None
    rng = np.random.default_rng(20261108)
    by_stratum = defaultdict(list)
    for cluster, values in groups.items():
        by_stratum[strata[cluster]].append(np.mean(values))
    samples = np.zeros(n)
    for values in by_stratum.values():
        values = np.asarray(values)
        samples += values[rng.integers(0, len(values), size=(n, len(values)))].sum(axis=1)/len(differences)
    return dict(difference=float(differences.mean()),
                ci95=np.quantile(samples, [.025, .975]).tolist(), clusters=len(differences))


def summarize(rows):
    groups = {'all': rows}
    for key in ('family', 'side', 'density', 'slack', 'scenarios'):
        for value in sorted(set(row[key] for row in rows)):
            groups[f'{key}={value}'] = [row for row in rows if row[key] == value]
    result = {}
    for name, subset in groups.items():
        item = dict(planning_records=len(subset),
                    clusters=len(set(row['cluster'] for row in subset)), factors={})
        for factor in ('0.1', '0.2', 'joint_pause'):
            item['factors'][factor] = {
                'methods': {method: {metric: float(np.mean([row['outcomes'][factor][method][metric]
                    for row in subset])) for metric in ('completion', 'collision_free_success', 'events')}
                    for method in METHODS},
                'paired_success_dp_minus_mprl': bootstrap(subset, 'collision_free_success', factor=factor),
                'paired_events_dp_minus_mprl': bootstrap(subset, 'events', factor=factor),
                'paired_success_pool_minus_mprl': bootstrap(subset, 'collision_free_success',
                    left='pool_count', factor=factor),
                'paired_success_dp_minus_pool': bootstrap(subset, 'collision_free_success',
                    right='pool_count', factor=factor)}
        item['objectives'] = {method: float(np.mean([row['methods'][method]['forecast_expected_conflicts']
            for row in subset if row['methods'][method]['forecast_expected_conflicts'] is not None]))
            for method in METHODS}
        item['timing_seconds'] = {method: dict(
            mean_forecast_inclusive=float(np.mean([row['methods'][method]['planning_seconds'] for row in subset])),
            mean_selector=float(np.mean([row['methods'][method]['selection_seconds'] for row in subset])))
            for method in METHODS}
        item['exact_agreement'] = all(row['exact_agreement'] for row in subset)
        item['candidate_failure_records'] = sum(not row['filtered_candidates'] for row in subset)
        item['score_choice_changes'] = sum(row['methods']['mprl_reset']['path'] !=
                                          row['methods']['pool_count']['path'] for row in subset)
        item['strict_pool_objective_improvements'] = sum(
            row['methods']['pool_count']['forecast_total_conflicts'] is not None and
            row['methods']['dp']['forecast_total_conflicts'] <
            row['methods']['pool_count']['forecast_total_conflicts'] for row in subset)
        item['dp_revisit_records'] = sum(row['methods']['dp']['has_revisit'] for row in subset)
        item['dp_retained_states_mean'] = float(np.mean([row['methods']['dp']['retained_states'] for row in subset]))
        item['dijkstra_expanded_states_mean'] = float(np.mean([row['methods']['dijkstra']['expanded_states'] for row in subset]))
        result[name] = item
    return result


def revisit_study(rounds=40):
    """Small crossing corridors permit exact simple-path search, no dominance hack."""
    from .exact_reference import solve
    records = []
    for length in (5, 7):
        for trial in range(rounds):
            allowed = {(x, 2) for x in range(length)} | {(2, y) for y in range(4)}
            obstacles = {(x, y) for y in range(4) for x in range(length)} - allowed
            problem = Problem(shape=(4, length), obstacles=obstacles, start=(0, 2),
                goal=(length-1, 2), human_starts=((2, 0),), human_goals=((2, 3),),
                horizon=length+1, scenarios=128)
            forecasts, _ = reset_worlds(problem, 128, derived_seed(trial+20261108, f'revisit:{length}'))
            unrestricted = solve(problem, forecasts)
            simple = solve(problem, forecasts, forbid_revisits=True)
            records.append(dict(length=length, trial=trial,
                unrestricted_count=unrestricted['forecast_total_conflicts'],
                loop_free_count=simple['forecast_total_conflicts'],
                unrestricted_path=unrestricted['path'], loop_free_path=simple['path']))
    return dict(records=records, trials=len(records),
        strict_improvements=sum(r['unrestricted_count'] < r['loop_free_count'] for r in records),
        mean_count_reduction=float(np.mean([(r['loop_free_count']-r['unrestricted_count'])/128 for r in records])))


def source_hashes():
    files = [Path(__file__), ROOT/'comparison_workflow/exact_reference.py',
        ROOT/'comparison_workflow/mprl_repaired.py', ROOT/'comparison_workflow/_support/forecast_fast.py',
        ROOT/'src/risk_aware_dp/planning.py', ROOT/'src/risk_aware_dp/_sparse.py',
        ROOT/'src/risk_aware_dp/sparse_kernel.cpp',
        ROOT/'src/risk_aware_dp/compact_kernel.cpp', ROOT/'src/risk_aware_dp/compact_layout.hpp']
    from .reference import implementation_hashes
    return {**implementation_hashes(), **{str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def run_study(*, rounds=20, execution_scenarios=16, output=None, memory=True,
              families=FAMILIES, sides=(12, 18), densities=(.02, .06),
              slacks=(2, 8), budgets=(64, 256), candidates=256, episodes=4000):
    from .exact_reference import solve
    from ._support.q_learning_literal import load_q_kernel
    prepare_default_planner()
    load_q_kernel()
    output = Path(output or ROOT/'manuscript/data/revision_study')
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, memory_rows = [], []
    started = time.perf_counter()
    total = len(families)*len(sides)*len(densities)*rounds*len(slacks)*len(budgets)
    for family in families:
        for side in sides:
            for density in densities:
                for trial in range(rounds):
                    cluster = f'{family}:{side}:{density}:{trial}'
                    seed = derived_seed(20261108, cluster)
                    geometry, distance = scene(family, side, density, seed)
                    for slack in slacks:
                        # One maximal ensemble; forecast-budget conditions use its prefix.
                        problem = Problem(**geometry, horizon=distance+slack,
                            scenarios=max(budgets), episodes=episodes)
                        ensemble, forecast_seconds = reset_worlds(problem, max(budgets),
                            derived_seed(seed, f'forecast:{slack}'))
                        raw, pool, generation_seconds, diagnostics = mprl_pool(problem,
                            derived_seed(seed, f'mprl:{slack}'), candidates)
                        pending = []
                        for budget in budgets:
                            current = Problem(**geometry, horizon=distance+slack,
                                scenarios=budget, episodes=episodes)
                            forecasts = ensemble[:budget]
                            # Measure actual independent budget forecasting, including
                            # setup/conversion. The returned data must match the prefix.
                            if budget != max(budgets):
                                timed_forecasts, current_forecast_seconds = reset_worlds(current,
                                    budget, derived_seed(seed, f'forecast:{slack}'))
                                if not np.array_equal(forecasts, timed_forecasts):
                                    raise AssertionError('Nested reset ensemble changed with budget')
                            else:
                                current_forecast_seconds = forecast_seconds
                            methods = {}
                            exact_results = {}
                            order = ('dp', 'dijkstra') if (trial+budget) % 2 else ('dijkstra', 'dp')
                            for exact_method in order:
                                before = time.perf_counter()
                                if exact_method == 'dp':
                                    exact_result = time_expanded_plan(forecasts, current.start, current.goal,
                                        current.shape, current.allowed_states, horizon=current.horizon)
                                else:
                                    exact_result = solve(current, forecasts)
                                exact_results[exact_method] = (exact_result, time.perf_counter()-before)
                            dp, dp_seconds = exact_results['dp']
                            dijkstra, dijkstra_seconds = exact_results['dijkstra']
                            before = time.perf_counter()
                            counts = forecast_counts(forecasts, current.shape)
                            counts_seconds = time.perf_counter()-before
                            choices = {}
                            for method, source, choices_pool in [('mprl_reset', True, pool),
                                    ('pool_count', False, pool), ('unfiltered_count', False, raw)]:
                                before = time.perf_counter()
                                choices[method] = (choose(choices_pool, counts, source=source,
                                    seed=derived_seed(seed, f'select:{slack}:{budget}')),
                                    time.perf_counter()-before)
                            for method, result, selection_seconds in (
                                    ('dp', dp, dp_seconds), ('dijkstra', dijkstra, dijkstra_seconds)):
                                path = result['path']
                                methods[method] = dict(path=path,
                                    forecast_total_conflicts=result['forecast_total_conflicts'],
                                    forecast_expected_conflicts=result['forecast_expected_conflicts'],
                                    selection_seconds=selection_seconds,
                                    planning_seconds=current_forecast_seconds+selection_seconds,
                                    cost_build_seconds=result.get('cost_build_seconds', result.get('histogram_seconds')),
                                    search_seconds=result.get('search_seconds', result.get('dp_seconds')),
                                    retained_states=result.get('retained_states', result.get('sparse_states', 0)),
                                    expanded_states=result.get('expanded_states'),
                                    has_revisit=len(set(path)) != len(path))
                            for method, (path, seconds) in choices.items():
                                count = path_count(path, counts)
                                methods[method] = dict(path=path, forecast_total_conflicts=count,
                                    forecast_expected_conflicts=None if count is None else count/budget,
                                    selection_seconds=counts_seconds+seconds,
                                    planning_seconds=current_forecast_seconds+generation_seconds+counts_seconds+seconds,
                                    has_revisit=False)
                            for method in METHODS:
                                path = methods[method]['path']
                                if path and int(direct_events(path, forecasts).sum()) != methods[method]['forecast_total_conflicts']:
                                    raise AssertionError(f'Direct selected-path score disagreed for {method}')
                            agree = ((dp['forecast_total_conflicts'], dp['steps']) ==
                                     (dijkstra['forecast_total_conflicts'], dijkstra['steps']))
                            if not agree:
                                raise AssertionError('Independent exact solvers disagree')
                            row = dict(cluster=cluster, family=family, side=side, density=density,
                                trial=trial, seed=seed, slack=slack, scenarios=budget,
                                humans=len(current.human_starts), traversable=len(current.allowed_states),
                                shortest_distance=distance, problem=problem_json(current),
                                raw_candidates=len(raw), filtered_candidates=len(pool),
                                generator_diagnostics=diagnostics, forecast_seconds=current_forecast_seconds,
                                generation_seconds=generation_seconds, methods=methods, exact_agreement=agree,
                                forecast_sha256=hashlib.sha256(forecasts.tobytes()).hexdigest())
                            pending.append(row)
                            if memory and trial == 0 and density == max(densities) and slack == max(slacks) and budget == max(budgets):
                                memory_rows.append(dict(family=family, side=side, humans=row['humans'],
                                    horizon=current.horizon, scenarios=budget, measurements=memory_measure(current, forecasts)))
                        # All budget-specific routes are fixed before execution.
                        # Every call creates fresh per-rollout back/order state.
                        execution = {str(factor): reset_worlds(problem, execution_scenarios,
                            derived_seed(seed, f'execution:{slack}'), factor)[0]
                            for factor in (.1, .2)}
                        execution['joint_pause'] = paused_execution(execution['0.1'],
                            derived_seed(seed, f'joint_pause:{slack}'))
                        for row in pending:
                            current = Problem(**row['problem'])
                            row['outcomes'] = {factor: {method: outcomes(row['methods'][method]['path'], current, future)
                                for method in METHODS} for factor, future in execution.items()}
                            row['execution_sha256'] = {factor: hashlib.sha256(future.tobytes()).hexdigest()
                                                       for factor, future in execution.items()}
                            rows.append(row)
                        if len(rows) % 20 == 0:
                            print(f'{len(rows)}/{total} planning records, {time.perf_counter()-started:.1f}s', flush=True)
    summary = summarize(rows)
    summary['revisits'] = revisit_study()
    summary['elapsed_seconds'] = time.perf_counter()-started
    manifest = dict(protocol='reset_world_review_revision_v1', base_seed=20261108,
        families=list(families), sides=list(sides), densities=list(densities), slacks=list(slacks),
        forecast_budgets=list(budgets), rounds=rounds, execution_scenarios=execution_scenarios,
        planning_records=len(rows), independent_scene_clusters=len(set(r['cluster'] for r in rows)),
        q_learning_episodes=episodes, candidate_cap=candidates, beta=.2,
        forecast_factor=.1, execution_factors=[.1, .2],
        structural_mismatch='Joint human pauses with probability .25 per time step/scenario: time-change the matched execution with cumulative nonpause draws, keeping legal joint paths. Separate pause RNG seed. Synthetic sensitivity, not calibrated human motion.',
        independent_reset='Each forecast/execution call constructs a new FastJointHumanForecaster; every scenario initializes back=-1 and order=identity. Forecast state never passed into execution.',
        methods=dict(dp='Compiled native DP with sparse feasible labels and dense lookup',
            dijkstra='Independent Python heap Dijkstra with independent integer event-cost construction',
            mprl_reset='Source Q learner + repaired generator/SIM; released score formula on complete reset forecasts; source padding defect excluded',
            pool_count='Same repaired filtered candidate pool, stable-ID event count',
            unfiltered_count='Same repaired raw candidate pool, stable-ID event count'),
        timing='Sequential single-process wall time, alternating DP/Dijkstra order by trial. Forecast-inclusive = fresh model construction + simulation + coordinate conversion + selector; candidate methods also include learner/environment setup, Q training, generation and filtering. Raw-pool count shares this pipeline timing including unused filtering. Compilation/import excluded. Python-vs-C++ comparison is implementation-specific.',
        memory='Fresh subprocess Linux /proc/self/status VmHWM in KiB, absolute selection-process resident high-water including interpreter, NumPy, common forecast input, and native allocations; excludes forecast-generation workspace and is not selector-only allocation. ru_maxrss retained diagnostically but inherits pre-exec parent peak and is not used. Six representative configurations, one seed each.',
        uncertainty='3000-replicate paired percentile bootstrap over scene clusters within fixed family/side/density strata, each retaining paired slack/budget conditions and execution batches; exploratory, no multiplicity adjustment.',
        limitations=['Procedural synthetic worlds, not recorded humans',
            'Pilot uses 256 candidates instead of original 2000; Q budget unchanged',
            'MPRL-reset uses source score formula with complete goal padding and fully reset simulator; not numeric reproduction of source protocol',
            'Slack/budget conditions reuse scenes; not independent trials',
            'Tiny corridor revisit experiment is mechanism evidence, not estimate of general revisit benefit',
            'Candidate ties use original seeded uniform choice; score-choice changes include differences between tied optimum sets',
            'Dijkstra and DP may choose different paths at identical cost/arrival; realized outcomes need not match'],
        python=sys.version, platform=platform.platform(), numpy=np.__version__, source_hashes=source_hashes())
    raw_hash = hashlib.sha256()
    raw_path = Path(str(output)+'_trials.jsonl.gz')
    with gzip.open(raw_path, 'wt') as handle:
        for row in rows:
            line = json.dumps(row, sort_keys=True)+'\n'
            raw_hash.update(line.encode())
            handle.write(line)
    manifest.update(status='complete', raw_records=dict(filename=raw_path.name,
        rows=len(rows), uncompressed_sha256=raw_hash.hexdigest(),
        compressed_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest()))
    for suffix, value in (('summary', summary), ('manifest', manifest), ('memory', memory_rows)):
        Path(str(output)+f'_{suffix}.json').write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    print(json.dumps(summary['all'], indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--execution-scenarios', type=int, default=16)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-memory', action='store_true')
    parser.add_argument('--memory-worker', choices=('dp', 'dijkstra'))
    parser.add_argument('--payload', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.memory_worker:
        return memory_worker(args.memory_worker, args.payload)
    kwargs = dict(rounds=args.rounds, execution_scenarios=args.execution_scenarios,
        output=args.output, memory=not args.no_memory)
    if args.smoke:
        kwargs.update(families=('rooms',), sides=(12,), densities=(.06,), slacks=(2,), budgets=(64,))
    run_study(**kwargs)


if __name__ == '__main__':
    main()
