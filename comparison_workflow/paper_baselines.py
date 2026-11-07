"""Adapters for the authors' recovered Table 5 baselines.

Author files remain in an external cache. Only their definitions are loaded;
GUI imports, module-level experiments and plotting entry points are excluded.
The function/class bodies, MDP rewards and RRT parameters are unchanged.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from functools import lru_cache
import copy
from collections import Counter, defaultdict
import hashlib
import heapq
import math
from pathlib import Path
import random
import time
import typing
from abc import ABC, abstractmethod

from .sources import DEFAULT_SOURCE_DIR, source_path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'https://github.com/GitAB2/Path_planning_mprl'
HISTORICAL_COMMIT = 'c5e974d4d5080d5dd8999f1e981fd39c51f29b28'
RRT_COMMIT = '3bd5a07351a56571179f0285133c96a055281c98'

# Immutable source pins are independent of the mutable cache manifest.
_SOURCES = {
    'astar': ('c5e974d4/method/a_star.py',
        'ecb7509205e5e43b7cfcd2cca82a5d6d784bbb2026c395ead549de3c240a80b2',
        HISTORICAL_COMMIT, 'method/a_star.py'),
    'mdp': ('c5e974d4/method/mdp.py',
        '03c9b93359f9d368f019741392bd73ff13728130a5ecf9bf37fb0b6ff5a842d4',
        HISTORICAL_COMMIT, 'method/mdp.py'),
    'environment': ('c5e974d4/environment.py',
        'b153612203493194b561b5e14c86e3370ecb41f4e406959820241d2146449fdc',
        HISTORICAL_COMMIT, 'environment.py'),
    'humans': ('c5e974d4/main.py',
        '0702b2a1e9665881f13edfe84b332fb10e58b7e2a455c515c97be76f4e613524',
        HISTORICAL_COMMIT, 'main.py'),
    'rrt': ('3bd5a073/method/rrt_star.py',
        '7bae0f029aafd60fe09b4afc252f54d5ef2b66f9f315a1e5a6108887ed9f452f',
        RRT_COMMIT, 'method/rrt_star.py'),
    'rrt_environment': ('3bd5a073/environment.py',
        'a16735e36f39d1be85d30a225f62f9a1bc17b39f9ccfd3df1d3dc368aad5d726',
        RRT_COMMIT, 'environment.py'),
}
_REQUIRES = {'astar': ('environment', 'astar'),
             'mdp': ('environment', 'humans', 'mdp'),
             'rrt': ('rrt_environment', 'rrt')}
_ALIASES = {'a*': 'astar', 'a_star': 'astar', 'authors_astar': 'astar',
            'rrt*': 'rrt', 'rrt_star': 'rrt'}


def _source(role, problem=None):
    problem = problem or {}
    relative, expected, commit, repository_path = _SOURCES[role]
    overrides = problem.get('baseline_source_paths', {})
    override = overrides.get(role, overrides.get('main') if role == 'humans' else None)
    source_dir = Path(problem.get('baseline_source_dir', DEFAULT_SOURCE_DIR))
    path = Path(override) if override else source_path(role, source_dir=source_dir)
    if not path.is_file():
        raise FileNotFoundError(f'Author {role} source is missing: {path}')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'Author {role} source hash differs from pinned snapshot: {path}')
    return path, {'repository': REPOSITORY, 'commit': commit,
        'repository_path': repository_path, 'local_path': str(path.resolve()),
        'sha256': actual, 'source_url': f'{REPOSITORY}/blob/{commit}/{repository_path}'}


def baseline_availability(source_dir=None):
    """Inspect source availability without importing GUI code or training."""
    problem = {'baseline_source_dir': source_dir} if source_dir is not None else {}
    result = {}
    for name, required in _REQUIRES.items():
        try:
            records = [_source(role, problem)[1] for role in required]
        except (OSError, ValueError) as error:
            result[name] = {'available': False, 'status': 'missing_or_unverified_source',
                            'reason': str(error)}
        else:
            result[name] = {'available': True, 'status': 'recovered_author_source',
                            'files': records}
    result['mprl'] = {'available': True, 'status': 'separate_trusted_source_adapter',
                     'reason': 'The workflow MPRL engine verifies the released implementation separately.'}
    return result


@lru_cache(maxsize=32)
def _compiled_definitions(filename, contents, names):
    tree = ast.parse(contents, filename=filename)
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                 and (names is None or node.name in names)]
    return compile(tree, filename, 'exec')


def _definitions(path, namespace, names=None):
    # Cache immutable code, never live classes/objects: each trial still gets
    # fresh globals and the caller still verifies the pinned source contents.
    selected = None if names is None else tuple(sorted(names))
    exec(_compiled_definitions(str(path), path.read_bytes(), selected), namespace)


def _namespace():
    import numpy as np
    namespace = dict(vars(typing))
    namespace.update(__name__='comparison_workflow.author_definitions',
        np=np, copy=copy, random=random, math=math, heapq=heapq,
        Counter=Counter, defaultdict=defaultdict, ABC=ABC,
        abstractmethod=abstractmethod, tqdm=lambda iterable, **kwargs: iterable,
        GridPos=typing.Tuple[int, int])
    return namespace


@contextmanager
def _private_randomness(seed):
    """Preserve the process-local execution RNGs even if a baseline raises."""
    import numpy as np
    old_python, old_numpy = random.getstate(), np.random.get_state()
    try:
        random.seed(int(seed))
        np.random.seed(int(seed) % (2**32))
        yield
    finally:
        random.setstate(old_python)
        np.random.set_state(old_numpy)


def _coordinates(raw):
    if raw is None:
        return []
    import numbers
    path = []
    for point in raw:
        if len(point) != 2 or any(isinstance(v, bool) or not isinstance(v, numbers.Integral)
                                  for v in point):
            raise ValueError('Author planner returned a noninteger grid coordinate')
        path.append((int(point[0]), int(point[1])))
    return path


def run_baseline(name, problem, *, seed):
    """Run an authentic static A*, human-aware tabular MDP, or RRT* planner.

    ``problem`` is a private baseline configuration mapping containing public
    geometry, human starts/goals, horizon and episode count. No execution tape
    or future observation is accepted. Returned paths are never repaired or
    truncated; the workflow applies the common mission deadline when scoring.
    """
    name = _ALIASES.get(str(name).lower(), str(name).lower())
    if name not in _REQUIRES:
        raise ValueError(f'No author adapter here for {name!r}; MPRL uses its trusted engine')
    preparation_started = time.perf_counter()
    mdp_backend = problem.get('mdp_backend', 'native') if name == 'mdp' else None
    if name == 'mdp' and mdp_backend not in ('native', 'python'):
        raise ValueError('MDP backend must be native or python')
    required = {role: _source(role, problem) for role in _REQUIRES[name]}
    namespace = _namespace()
    environment_role = 'rrt_environment' if name == 'rrt' else 'environment'
    _definitions(required[environment_role][0], namespace, {'Env'})
    if name == 'mdp':
        _definitions(required['humans'][0], namespace,
                     {'Agent', 'HumanAgent', 'MultiHumanSimulator'})
    _definitions(required[name][0], namespace)
    start, goal = tuple(problem['start']), tuple(problem['goal'])
    shape = tuple(problem['shape'])
    obstacles = set(map(tuple, problem['obstacles']))
    env = namespace['Env'](start, goal, obstacles, shape)
    horizon = int(problem.get('horizon', 80))
    native_train = None
    if mdp_backend == 'native':
        from .mdp_native import prepare, train_mdp
        prepare()
        native_train = train_mdp
    preparation_seconds = time.perf_counter()-preparation_started
    settings = {}
    with _private_randomness(seed):
        wall, cpu = time.perf_counter(), time.process_time()
        if name == 'astar':
            raw = namespace['AStarAgent'](env).a_star_search(start, goal)
        elif name == 'rrt':
            settings = {'max_iter': 5000, 'goal_sample_rate': .1, 'rewire_radius': 3.}
            raw = namespace['rrt_star'](env, start, goal, **settings)
        else:
            starts = list(map(tuple, problem['human_starts']))
            human_goals = list(map(tuple, problem.get('human_goals', problem.get('goals', ()))))
            if not starts or len(starts) != len(human_goals):
                raise ValueError('MDP requires matching nonempty public human starts/goals')
            episodes = int(problem.get('episodes', 4000))
            if episodes < 1:
                raise ValueError('MDP episode count must be positive')
            settings = {'episodes': episodes, 'alpha': float(problem.get('alpha', .7)),
                        'gamma': float(problem.get('gamma', .9)),
                        'epsilon': float(problem.get('epsilon', .7))}
            agent = namespace['QLearningAgent'](env, list(range(env.n_actions)), episodes)
            # Historical evaluation_mdp uses this constructor's original
            # steps_per_sim default; learning itself calls _simulate_step.
            humans = namespace['MultiHumanSimulator'](env, starts, human_goals, len(starts))
            if native_train is None:
                q, _ = agent.q_learning_with_human(settings['alpha'], settings['gamma'],
                    settings['epsilon'], start, goal, humans)
            else:
                q, _ = native_train(agent, humans, settings['alpha'], settings['gamma'],
                    settings['epsilon'], start, goal)
            raw = namespace['path_generator_with_human'](env, q, start, goal, horizon)
        seconds, cpu_seconds = time.perf_counter()-wall, time.process_time()-cpu
    path = _coordinates(raw)
    reached = bool(path and path[-1] == goal)
    status = ('no_path' if not path else 'over_budget' if len(path)-1 > horizon
              else 'planned' if reached else 'incomplete_path')
    caveat = ('Recovered author code, not verified as the generator of final Table 5. '
              'A* and the historical RRT* driver use static geometry without human-risk costs.')
    return {'path': path, 'status': status, 'source_planned_steps': max(0, len(path)-1),
        'source_reached_goal': reached, 'wall_seconds': seconds,
        'cpu_seconds': cpu_seconds, 'preparation_wall_seconds': preparation_seconds, 'provenance': {
            'method': name, 'implementation': ('source_equivalent_native_mdp'
                if mdp_backend == 'native' else 'unchanged_recovered_author_definitions'),
            'mdp_backend': mdp_backend,
            'files': [required[role][1] for role in _REQUIRES[name]],
            'settings': settings, 'publication_fidelity': caveat,
            'timing_scope': 'Planner construction/training/route generation; source loading and environment construction excluded',
            'rng_isolation': 'Process-local Python and NumPy states restored after method call'}}
