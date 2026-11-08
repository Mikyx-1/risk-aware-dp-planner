"""Run source-backed Table 5 methods on one shared, held-out execution future."""
import copy
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import inspect
import json
import multiprocessing
from pathlib import Path
import random
import sys
import time
import traceback
import numpy as np

from .core import (Problem, call_planner, derived_seed, isolated_rng, load_planner,
                   normalize_result, prepare_default_planner, validate_path)
from .paper_baselines import baseline_availability, run_baseline

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('mprl', 'astar', 'mdp', 'rrt', 'candidate')
MPRL_PINS = {
    'main.py': '602f360b52899cab1635bd8687638e9bdecc12d6bf844637c16c942551a1a07f',
    'environment.py': '00af929e900f6a82d41bd0cb1363eef93dab513559cd42f8b110c93e5394d038',
    'mluti_paths.py': 'e503b5062e0a6dcfaf351fee8790a304b2f61ae06875db75f88e46ebb283b46d',
    'method/mprl.py': '8bf08c843b21887708c7d7c0929a078826688ccbf3100cec7ae656d77bb5b838',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dependencies():
    from . import reference as base
    from ._support.execution_tapes import capture_tape, score_path
    return base, capture_tape, score_path


def coverage(source_dir=None):
    from .sources import source_record
    result = baseline_availability(source_dir)
    try:
        base, _, _ = dependencies()
        files = [source_record(role, source_dir=source_dir)
                 for role in (*base.MPRL_ROLES, 'warehouse_map')]
        result['mprl'] = {'available': True, 'status': 'source_equivalent_accelerated_release', 'files': files}
    except (OSError, ValueError, ImportError) as error:
        result['mprl'] = {'available': False, 'status': 'missing_or_unverified_source', 'reason': str(error)}
    return result


def make_problem(k, config):
    if config.get('smoke'):
        return Problem((3, 4), frozenset(), (0, 0), (3, 0),
            ((3, 2), (0, 2))[:k], ((0, 2), (3, 2))[:k],
            horizon=8, scenarios=config['scenarios'], episodes=config['episodes'])
    if config.get('configuration_id'):
        from .configurations import resolve_configuration
        problem = resolve_configuration(config['configuration_id'], config)
        if len(problem.human_starts) != k:
            raise ValueError('Configuration human count differs from scheduled trial')
        return problem
    from .reference import read_map
    start, goal, starts, goals, shape, obstacles = read_map(config.get('baseline_source_dir'))
    return Problem(tuple(shape), frozenset(obstacles), tuple(start), tuple(goal),
        tuple(map(tuple, starts[:k])), tuple(map(tuple, goals[:k])),
        config['horizon'], config['scenarios'], config['episodes'])


def _same_numpy(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def _clone_execution_simulator(simulator):
    """Copy the pinned simulator's mutable state without recopying geometry.

    Source reset/step only write agent fields, paths, neighbor-cache entries,
    the agent order and the conflict counter. The shared environment and tuple
    coordinates are read-only during execution. Unknown object layouts retain
    the general deepcopy behavior.
    """
    simulator_fields = {'env', 'num_agents', 'steps_per_sim', 'agents', 'conflict_count'}
    agent_fields = {'state', 'goal', 'back_point', 'path', 'agent_id',
                    'num_neighbors', 'neighbors_cache', 'factor', 'env'}
    if (set(getattr(simulator, '__dict__', ())) != simulator_fields
            or any(set(getattr(agent, '__dict__', ())) != agent_fields
                   for agent in simulator.agents)):
        return copy.deepcopy(simulator)
    cloned = copy.copy(simulator)
    cloned.agents = []
    for agent in simulator.agents:
        human = copy.copy(agent)
        human.path = list(agent.path)
        human.neighbors_cache = {point: list(neighbors)
                                 for point, neighbors in agent.neighbors_cache.items()}
        cloned.agents.append(human)
    return cloned


def _prepare_kernels(config):
    """Compile once before spawning workers, avoiding redundant cold builds."""
    if config.get('algorithm', 'dp') == 'dp':
        prepare_default_planner()
    from ._support.forecast_literal import load_kernel
    from ._support.q_learning_literal import load_q_kernel
    load_kernel()
    load_q_kernel()
    if config.get('mdp_backend', 'native') == 'native':
        from .mdp_native import prepare
        prepare()


def _trial_cache(problem, seed, config, base):
    from .cache import TrialCache
    if not config.get('baseline_cache'):
        return None
    identity = {'author_sources': coverage(config.get('baseline_source_dir')),
        'source_helpers': base.implementation_hashes(config.get('baseline_source_dir')),
        'harness': {name: digest(Path(__file__).parent/name) for name in
                    ('engine.py', 'core.py', 'paper_baselines.py', 'mprl_failures.py')},
        'python': sys.version, 'numpy': np.__version__}
    backend = config.get('mdp_backend', 'native')
    if backend == 'native':
        identity['mdp_acceleration'] = {name: digest(Path(__file__).parent/name) for name in
            ('mdp_native.py', 'mdp_acceleration_kernel.cpp')}
    parameters = {**problem.baseline_config(), 'candidates': config['candidates'],
                  'mdp_backend': backend,
                  'baseline_failures': config.get('baseline_failures', 'abort'),
                  'mprl_variant': config.get('mprl_variant', 'repaired')}
    from .reference import mprl_metadata
    parameters['world_protocol'] = mprl_metadata(parameters['mprl_variant'])['world_protocol']
    if parameters['mprl_variant'] == 'repaired':
        identity['mprl_repair_sha256'] = digest(Path(__file__).parent/'mprl_repaired.py')
    return TrialCache(config['baseline_cache'], parameters, seed, identity)


def _record(problem, k, seed, selected, tape, output, forecast_hash, *, cache_hit=False,
            source_exact=True, mprl_variant='released'):
    from .overall import shortest_path_steps
    _, _, score_path = dependencies()
    results, paths = {}, {}
    for method in METHODS:
        value = dict(selected[method])
        path = validate_path(value.pop('path'), problem, allow_incomplete=True)
        if len(path)-1 > problem.horizon:
            raise ValueError('Execution path exceeds the common tape horizon')
        scored = score_path(path, tape, problem.goal)
        results[method] = {**value, 'path_steps': len(path)-1,
            'source': scored['source'], 'physical': scored['corrected_unique_human_steps']}
        paths[method] = path
    cache = Path(output)/'tapes'/f'K{k}_seed{seed}.npz'
    np.savez_compressed(cache, positions_by_id=tape.positions_by_id,
        order=tape.order, human_ids=np.asarray(tape.human_ids, np.int32))
    from .reference import mprl_metadata
    metadata = mprl_metadata(mprl_variant)
    return {'humans': k, 'seed': seed, 'paths': paths, 'results': results,
        'mprl_variant': mprl_variant, 'world_protocol': metadata['world_protocol'],
        'shortest_path_steps': shortest_path_steps(problem),
        'forecast_sha256': forecast_hash,
        'actual_forecast_shape': [problem.scenarios, k, problem.horizon+1, 2],
        'all_paths_selected_before_execution': True, 'source_evaluator_exact': source_exact,
        'cache_hit': cache_hit, 'tape': str(cache.relative_to(output)), 'tape_sha256': digest(cache)}


class PlanningClock:
    def __init__(self, *, monotonic=False):
        self.calls = []
        self.monotonic = monotonic

    def time(self):
        value = time.perf_counter() if self.monotonic else time.time()
        self.calls.append((value, time.process_time()))
        return value


def run_trial(k, seed, config, output):
    """All planner calls finish before capture_tape is allowed to run."""
    base, capture_tape, score_path = dependencies()
    from .reference import load_definitions, mprl_metadata
    from ._support.forecast_literal import load_kernel
    from ._support.q_learning_literal import load_q_kernel
    prepared = time.perf_counter()
    variant = config.get('mprl_variant', 'repaired')
    variant_metadata = mprl_metadata(variant)
    problem = make_problem(k, config)
    planner = load_planner(config['algorithm'])
    if config['algorithm'] == 'dp':
        prepare_default_planner()
    trial_cache = _trial_cache(problem, seed, config, base)
    if trial_cache is not None and trial_cache.exists():
        forecasts, selected, metadata = trial_cache.load_inputs()
        cache_preparation = time.perf_counter()-prepared
        uses_forecasts = bool(getattr(planner, 'uses_forecasts', True))
        candidate = call_planner(planner, problem, forecasts if uses_forecasts else None,
            derived_seed(seed, 'candidate-private-planning'))
        wall = metadata['shared_forecast_wall_seconds'] if uses_forecasts else 0.
        cpu = metadata['shared_forecast_cpu_seconds'] if uses_forecasts else 0.
        candidate.update(shared_forecast_wall_seconds=wall,
            uses_shared_forecasts=uses_forecasts,
            planning_wall_seconds=candidate['selection_wall_seconds']+wall,
            planning_cpu_seconds=candidate['selection_cpu_seconds']+cpu)
        selected['candidate'] = candidate
        # The new candidate is fixed BEFORE any cached execution tape is read.
        tape = trial_cache.load_tape(after_selection=True)
        row = _record(problem, k, seed, selected, tape, output,
            metadata['forecast_content_sha256'], cache_hit=True,
            source_exact=metadata['source_evaluator_exact'], mprl_variant=variant)
        row['baseline_cache_key'] = trial_cache.key
        row['preparation_seconds_excluded_from_planning'] = cache_preparation
        return row
    context = {}
    base.initialize('workflow', source_dir=config.get('baseline_source_dir'),
                    mprl_variant=variant, problem=problem, context=context)
    if variant == 'repaired':
        learner = base.SOURCE['MPRLQLearningAgent']
        initialize_learner = learner.__init__

        def timed_learner(self, *args, **kwargs):
            before, cpu = time.perf_counter(), time.process_time()
            initialize_learner(self, *args, **kwargs)
            context['mprl_learner_setup_wall'] = time.perf_counter()-before
            context['mprl_learner_setup_cpu'] = time.process_time()-cpu

        learner.__init__ = timed_learner
        simulator_type = base.SOURCE['MultiHumanSimulator']
        initialize_simulator = simulator_type.__init__

        def timed_simulator(self, *args, **kwargs):
            before, cpu = time.perf_counter(), time.process_time()
            initialize_simulator(self, *args, **kwargs)
            context['shared_simulator_setup_wall'] = time.perf_counter()-before
            context['shared_simulator_setup_cpu'] = time.process_time()-cpu

        simulator_type.__init__ = timed_simulator
    load_kernel()
    load_q_kernel()
    base.MAP = (problem.start, problem.goal, list(problem.human_starts),
        list(problem.human_goals), problem.shape, set(problem.obstacles))
    base.CONFIG = (problem.start, problem.goal, set(problem.obstacles), problem.shape,
        k, problem.scenarios, problem.horizon, .7, .9, .7, problem.episodes,
        list(problem.human_starts), list(problem.human_goals), .2)
    generator_init = base.SOURCE['MultiPathGenerator'].__init__
    def configured_generator(self, *args, **kwargs):
        kwargs['N'] = config['candidates']
        return generator_init(self, *args, **kwargs)
    base.SOURCE['MultiPathGenerator'].__init__ = configured_generator
    clock = PlanningClock(monotonic=variant == 'repaired')
    base.SOURCE['time'] = clock
    literal_evaluate = load_definitions(config.get('baseline_source_dir'))['Evaluation_collision_with_human']
    base.CONTEXT = {'seed': seed, 'phases': {}}
    if variant == 'released' and config.get('baseline_failures', 'abort') == 'record':
        from .mprl_failures import install_missing_q_guard
        install_missing_q_guard(base.SOURCE, problem, context)
    simulate = base.SOURCE['MultiHumanSimulator'].simulate

    def forecast_with_cpu(simulator, *args, **kwargs):
        cpu = time.process_time()
        private = (isolated_rng(derived_seed(seed, 'common-forecast-v1'))
                   if variant == 'repaired' else nullcontext())
        with private:
            value = simulate(simulator, *args, **kwargs)
        context['forecast_cpu'] = time.process_time()-cpu
        return value

    base.SOURCE['MultiHumanSimulator'].simulate = forecast_with_cpu

    def compare(original_path, simulator, goal):
        execution_py, execution_np = random.getstate(), np.random.get_state()
        before, cpu = time.perf_counter(), time.process_time()
        forecasts = base.ACCEL.latest_forecast.batch.coordinates().transpose(0, 2, 1, 3)
        conversion_wall, conversion_cpu = time.perf_counter()-before, time.process_time()-cpu
        if forecasts.shape != (problem.scenarios, k, problem.horizon+1, 2):
            raise AssertionError('Human-count or forecast-horizon mismatch')
        forecast_hash = hashlib.sha256(forecasts.tobytes()).hexdigest()
        uses_forecasts = bool(getattr(planner, 'uses_forecasts', True))
        candidate = call_planner(planner, problem, forecasts if uses_forecasts else None,
            derived_seed(seed, 'candidate-private-planning'))
        forecast_wall = base.CONTEXT['phases']['forecasting_with_state_propagation']
        shared_wall = forecast_wall+conversion_wall+context.get('shared_simulator_setup_wall', 0.)
        shared_cpu = context['forecast_cpu']+conversion_cpu+context.get('shared_simulator_setup_cpu', 0.)
        allocated_wall = shared_wall if uses_forecasts else 0.
        allocated_cpu = shared_cpu if uses_forecasts else 0.
        candidate.update(shared_forecast_wall_seconds=allocated_wall,
            uses_shared_forecasts=uses_forecasts,
            planning_wall_seconds=candidate['selection_wall_seconds']+allocated_wall,
            planning_cpu_seconds=candidate['selection_cpu_seconds']+allocated_cpu)
        failure = context.get('mprl_planning_failure')
        no_candidate = bool(context.get('mprl_no_complete_candidate'))
        mprl = normalize_result(None if failure or no_candidate else original_path, problem)
        if len(clock.calls) != 2:
            raise AssertionError('MPRL planning timer boundaries changed')
        mprl.update(planning_wall_seconds=clock.calls[1][0]-clock.calls[0][0],
            planning_cpu_seconds=clock.calls[1][1]-clock.calls[0][1],
            provenance=dict(variant_metadata))
        if variant == 'repaired':
            setup_wall = context['mprl_learner_setup_wall']
            setup_cpu = context['mprl_learner_setup_cpu']
            simulator_wall = context['shared_simulator_setup_wall']
            simulator_cpu = context['shared_simulator_setup_cpu']
            mprl['planning_wall_seconds'] += setup_wall+simulator_wall
            mprl['planning_cpu_seconds'] += setup_cpu+simulator_cpu
            mprl['provenance'].update(learner_setup_wall_seconds=setup_wall,
                learner_setup_cpu_seconds=setup_cpu,
                simulator_setup_wall_seconds=simulator_wall,
                simulator_setup_cpu_seconds=simulator_cpu,
                timing_scope='Legal-action cache and human simulator setup, Q training, candidate generation, filtering, shared forecasting and risk selection; environment construction excluded')
        if no_candidate:
            mprl['provenance']['no_complete_candidate'] = True
        if 'mprl_repair_diagnostics' in context:
            mprl['provenance']['repair_diagnostics'] = context['mprl_repair_diagnostics']
        if failure:
            failed_wall, failed_cpu = context['mprl_failure_clock']
            mprl.update(planning_wall_seconds=failed_wall-clock.calls[0][0],
                planning_cpu_seconds=failed_cpu-clock.calls[0][1],
                provenance={**variant_metadata, 'planning_failure': failure,
                    'timing_scope': 'Training and attempted generation until the source exception; common forecast continuation excluded'})
        selected = {'mprl': mprl, 'candidate': candidate}
        for method in ('astar', 'mdp', 'rrt'):
            parameters = problem.baseline_config()
            if method == 'mdp':
                parameters['mdp_backend'] = config.get('mdp_backend', 'native')
            if config.get('baseline_source_dir'):
                parameters['baseline_source_dir'] = config['baseline_source_dir']
            result = run_baseline(method, parameters, seed=derived_seed(seed, method+'-private-planning'))
            raw = None if result['status'] == 'no_path' else result['path']
            selected[method] = {**normalize_result(raw, problem),
                'planning_wall_seconds': result['wall_seconds'],
                'planning_cpu_seconds': result['cpu_seconds'], 'provenance': result['provenance']}
        if random.getstate() != execution_py or not _same_numpy(np.random.get_state(), execution_np):
            raise AssertionError('A planner changed the common execution RNG state')
        if hashlib.sha256(forecasts.tobytes()).hexdigest() != forecast_hash:
            raise AssertionError('A planner changed common forecast data')
        # No execution future exists until every method has fixed its route.
        if variant == 'repaired':
            execution_seed = derived_seed(seed, 'common-execution-v1')
            with isolated_rng(execution_seed):
                tape = capture_tape(simulator, problem.horizon,
                                    clone_simulator=_clone_execution_simulator)
            with isolated_rng(execution_seed):
                actual = literal_evaluate(original_path, _clone_execution_simulator(simulator), goal)
        else:
            tape = capture_tape(simulator, problem.horizon,
                                clone_simulator=_clone_execution_simulator)
            after_py, after_np = random.getstate(), np.random.get_state()
            random.setstate(execution_py)
            np.random.set_state(execution_np)
            actual = literal_evaluate(original_path, _clone_execution_simulator(simulator), goal)
            random.setstate(after_py)
            np.random.set_state(after_np)
        expected = score_path(original_path, tape, goal)['source_values']
        if actual != expected:
            raise AssertionError('Original source scoring differs from common-tape replay')
        context['row'] = _record(problem, k, seed, selected, tape, output, forecast_hash,
                                 mprl_variant=variant)
        context['forecasts'] = forecasts
        context['shared_wall'] = shared_wall
        context['shared_cpu'] = shared_cpu
        return expected

    base.SOURCE['Evaluation_collision_with_human'] = compare
    preparation_seconds = time.perf_counter()-prepared
    base.SOURCE['evaluation_mprl']((seed-123, base.CONFIG))
    if 'row' not in context:
        raise RuntimeError('Released MPRL did not produce a comparison trial')
    context['row']['preparation_seconds_excluded_from_planning'] = preparation_seconds
    if trial_cache is not None:
        trial_cache.save(context['forecasts'], context['row'], output,
            context['shared_wall'], context['shared_cpu'])
        context['row']['baseline_cache_key'] = trial_cache.key
    return context['row']


def _job(payload):
    k, seed, config, output = payload
    try:
        row = run_trial(k, seed, config, output)
        if config.get('configuration_id'):
            row['configuration_id'] = config['configuration_id']
            row['configuration'] = _configuration_metadata(config['configuration_id'], config)
        return row
    except Exception:
        return {'humans': k, 'seed': seed, 'configuration_id': config.get('configuration_id'),
                'error': traceback.format_exc()}


def _configuration_metadata(name, config):
    """Record the actual selected deadline, including an explicit override."""
    from .configurations import configuration_details, resolve_configuration
    details = configuration_details(name)
    problem = resolve_configuration(name, config)
    details['human_starts'] = [list(point) for point in problem.human_starts]
    details['human_goals'] = [list(point) for point in problem.human_goals]
    if config.get('horizon_override') is not None:
        details['horizon'] = config['horizon_override']
        details['paper_configuration'] = (
            details['paper_configuration']
            and details['horizon'] == configuration_details(name)['horizon'])
    return details


def _json_default(value):
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, default=_json_default)+'\n')


def run_study(config, output, *, trial_runner=None, availability=None):
    """Freeze a study; a real implementation error leaves an incomplete manifest."""
    from .reporting import write_reports
    from .overall import ScoreSettings
    config = dict(config)
    metric = ScoreSettings.from_config(config)
    config['score_weights'] = dict(metric.weights)
    config['planning_budget_seconds'] = metric.planning_budget_seconds
    config.setdefault('algorithm', 'dp')
    config.setdefault('workers', 1)
    config.setdefault('rounds', 100)
    config.setdefault('humans', [2, 4, 6, 8, 10])
    config.setdefault('scenarios', 2000)
    config.setdefault('episodes', 4000)
    config.setdefault('mdp_backend', 'native')
    config.setdefault('mprl_variant', 'repaired')
    from .reference import mprl_metadata
    variant_metadata = mprl_metadata(config['mprl_variant'])
    config.setdefault('candidates', 2000)
    config.setdefault('horizon', 80)
    config.setdefault('seed', 20261105)
    if config.get('baseline_failures', 'abort') not in ('abort', 'record'):
        raise ValueError('Baseline failure policy must be abort or record')
    if any(type(config[n]) is not int or config[n] < 1 for n in
           ('workers', 'rounds', 'scenarios', 'episodes', 'candidates', 'horizon')):
        raise ValueError('Study counts and budgets must be positive integers')
    if config['mdp_backend'] not in ('native', 'python'):
        raise ValueError('MDP backend must be native or python')
    if (config.get('horizon_override') is not None
            and (type(config['horizon_override']) is not int or config['horizon_override'] < 1)):
        raise ValueError('An explicit horizon override must be a positive integer')
    configurations = config.get('configurations')
    if configurations is not None:
        from .configurations import configuration_source, resolve_configuration
        if not configurations or len(set(configurations)) != len(configurations):
            raise ValueError('Use distinct, nonempty named configurations')
        details = [_configuration_metadata(name, config) for name in configurations]
        map_sources = {name: configuration_source(name, config.get('baseline_source_dir'))
                       for name in configurations}
        for name in configurations:
            resolve_configuration(name, config)
        ks = [item['humans'] for item in details]
        config['humans'] = ks
    else:
        ks = config['humans']
        if not ks or len(ks) != len(set(ks)) or any(type(k) is not int or k not in (2, 4, 6, 8, 10) for k in ks):
            raise ValueError('Use distinct Table 5 human counts from 2,4,6,8,10')
    if type(config['seed']) is not int or config['seed'] < 0 or config['seed']+len(ks)*config['rounds'] > 2**32:
        raise ValueError('Seed range must fit the source NumPy uint32 interface')
    if config.get('smoke') and (ks != [2] or configurations is not None):
        raise ValueError('Synthetic smoke mode uses K=2 only')
    if trial_runner is not None and config['workers'] != 1:
        raise ValueError('An injected test runner requires one worker')
    available = coverage(config.get('baseline_source_dir')) if availability is None else availability
    missing = [method for method in METHODS[:-1] if not available.get(method, {}).get('available')]
    if missing:
        raise ValueError('Cannot compare all Table 5 methods; missing/unverified: '+', '.join(missing))
    planner = load_planner(config['algorithm'])
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite a study: {output}')
    output.mkdir(parents=True)
    (output/'tapes').mkdir()
    sources = {str(path): digest(path) for path in Path(__file__).parent.glob('*.py')}
    if config['mdp_backend'] == 'native':
        kernel_source = Path(__file__).parent/'mdp_acceleration_kernel.cpp'
        sources[str(kernel_source.resolve())] = digest(kernel_source)
    if configurations is not None:
        sources.update({source['local_path']: source['sha256'] for source in map_sources.values()})
    filename = inspect.getsourcefile(planner)
    if filename:
        sources[str(Path(filename).resolve())] = digest(filename)
    if config['algorithm'] == 'dp':
        implementation = ROOT/'src/risk_aware_dp/planning.py'
        sources[str(implementation)] = digest(implementation)
    for asset in getattr(planner, 'comparison_files', ()):
        path = Path(asset).expanduser().resolve()
        sources[str(path)] = digest(path)
    if trial_runner is None:
        base, _, _ = dependencies()
        sources.update(base.implementation_hashes(config.get('baseline_source_dir')))
    manifest = {'status': 'running', 'coverage_complete': True, 'coverage': available,
        'mprl': variant_metadata, 'world_protocol': variant_metadata['world_protocol'],
        'overall_metric': metric.to_dict(),
        'methods': list(METHODS), 'config': config, 'source_sha256': sources,
        'protocol': 'All Table 5 methods plus candidate; common source-carryover human future generated only after all routes are selected',
        'timing_scope': 'Warm implementation-specific planning. Candidate cost allocates common forecast time plus its selection; parallel times diagnostic. Preparation/compilation/import and tape scoring excluded.',
        'source_fidelity': 'Recovered author snapshots; A* and RRT lack human-risk penalties described in manuscript. No exact published Table 5 numeric reproduction claim.',
        'seed_policy': 'Disjoint per-K uint32 trial ranges; baseline and candidate private planning seeds are derived separately and never supplied as execution state.',
        'started_unix': time.time()}
    if config['mprl_variant'] == 'repaired':
        manifest.update(
            timing_scope='Warm planning including MPRL learner/legal-action cache and human simulator construction; candidate shared forecast allocation includes simulator setup. Environment construction, compilation/import, tape capture and scoring excluded. Parallel times diagnostic.',
            source_fidelity='Recovered author snapshots with an explicitly labeled MPRL generator repair; repaired MPRL is not source-equivalent. No exact published numeric reproduction claim.',
            seed_policy='Disjoint per-configuration uint32 trials; private planner RNGs; independently derived common-forecast-v1 and common-execution-v1 seeds. Original simulator forecast carryover is retained. Released and repaired world protocols are not paired across studies.')
    if configurations is not None:
        missing_paper_methods = ['dqn'] if any(
            'dqn' in item.get('methods_in_paper', []) or
            'dqn' in item.get('comparison_methods', []) for item in details) else []
        manifest.update(configurations=details,
            configuration_sources=map_sources,
            paper_method_coverage_complete=not missing_paper_methods,
            missing_paper_methods=missing_paper_methods,
            dqn_status='Author implementation not identified; not substituted with a generic DQN',
            protocol='All available recovered author methods plus candidate; named map/human/deadline configurations; common execution generated only after route selection')
    _write(output/'manifest.json', manifest)
    jobs = [(k, config['seed']+i*config['rounds']+j,
             {**config, 'configuration_id': configurations[i]} if configurations is not None else config, output)
            for i, k in enumerate(ks) for j in range(config['rounds'])]
    if config['workers'] > 1 and configurations is not None:
        # Dispatch expensive maps first so they do not leave idle workers at
        # the end. Configuration/seed pairing and report order stay unchanged.
        costs = {item['id']: item['shape'][0]*item['shape'][1]*(item['humans']+4)
                 for item in details}
        jobs.sort(key=lambda job: costs[job[2]['configuration_id']], reverse=True)
    expected_ids = {(job_config.get('configuration_id', k), seed) for k, seed, job_config, _ in jobs}
    observed_ids = set()
    rows, pool = [], None
    started = time.perf_counter()
    try:
        if config['workers'] == 1:
            def sequential_rows():
                for k, seed, job_config, _ in jobs:
                    row = trial_runner(k, seed, job_config, output) if trial_runner is not None else _job((k, seed, job_config, output))
                    if configurations is not None:
                        row.setdefault('configuration_id', job_config['configuration_id'])
                        row.setdefault('configuration', _configuration_metadata(job_config['configuration_id'], job_config))
                    yield row
            iterator = sequential_rows()
        else:
            _prepare_kernels(config)
            pool = multiprocessing.get_context('spawn').Pool(config['workers'])
            iterator = pool.imap_unordered(_job, jobs)
        with (output/'trials.jsonl').open('x') as stream:
            for row in iterator:
                rows.append(row)
                stream.write(json.dumps(row)+'\n')
                stream.flush()
                if 'error' in row:
                    raise RuntimeError(f"Comparison failed at K={row.get('humans')}, seed={row.get('seed')}:\n{row['error']}")
                identity = (row.get('configuration_id') if configurations is not None else row.get('humans'), row.get('seed'))
                if identity not in expected_ids or identity in observed_ids:
                    raise ValueError('Worker returned an unexpected or duplicated human-count/seed pair')
                if configurations is not None:
                    expected_details = _configuration_metadata(row['configuration_id'], config)
                    if row.get('humans') != expected_details['humans']:
                        raise ValueError('Worker returned a human count that differs from its configuration')
                    supplied_details = row.get('configuration', {})
                    if any(supplied_details.get(key) != expected_details[key]
                           for key in ('id', 'shape', 'humans', 'horizon')):
                        raise ValueError('Worker returned configuration metadata that differs from its scheduled problem')
                observed_ids.add(identity)
                if len(rows) % 10 == 0 or len(rows) == len(jobs):
                    elapsed = time.perf_counter()-started
                    print(json.dumps({'completed': len(rows), 'requested': len(jobs),
                        'workers': config['workers'], 'elapsed_seconds': round(elapsed, 2),
                        'trials_per_second': round(len(rows)/elapsed, 2),
                        'output': str(output)}), flush=True)
        if pool is not None:
            pool.close()
            pool.join()
            pool = None
        if observed_ids != expected_ids:
            raise RuntimeError('Study is missing planned human-count/seed pairs')
        if any(digest(path) != expected for path, expected in sources.items()):
            raise RuntimeError('Planner or baseline source changed during the study')
        manifest['status'] = 'complete'
        manifest['finished_unix'] = time.time()
        manifest['trials_sha256'] = digest(output/'trials.jsonl')
        summary = write_reports(output, rows, manifest)
        if not summary['complete']:
            raise RuntimeError('Comparison report detected incomplete coverage or invalid results')
        _write(output/'manifest.json', manifest)
        return summary
    except BaseException as error:
        if pool is not None:
            pool.terminate()
            pool.join()
        manifest.update(status='failed', run_error=f'{type(error).__name__}: {error}', finished_unix=time.time())
        _write(output/'manifest.json', manifest)
        try:
            write_reports(output, rows, manifest)
        except Exception as report_error:
            _write(output/'summary.json', {'complete': False,
                'issues': [manifest['run_error'], f'Report error: {report_error}']})
            (output/'report.md').write_text('# Incomplete comparison\n\n'+manifest['run_error']+'\n')
        raise
