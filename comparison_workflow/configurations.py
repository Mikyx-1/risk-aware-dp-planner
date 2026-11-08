"""Pinned benchmark problems for the paper's map and human-count scenarios.

Table 4 uses one human crossing from the upper-right to the lower-left.
Table 5 uses the manuscript's different, ordered list of ten human pairs.
In particular, those two K=1 problems on the 40x40 map are distinct.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import random
import re

from .core import Problem


ROOT = Path(__file__).resolve().parents[1]
MAP_COMMIT = 'c5e974d4d5080d5dd8999f1e981fd39c51f29b28'
MAP_PINS = {
    10: 'b9ae4b26cc9a28d06875ef699fee0e0671a01fa1df1af38cafd1aac1a99ba095',
    20: 'c6ee25567f61db456ec3ed1aee7c225e10b1ca05e7466f23b346f4b3b2767e99',
    40: '77f29632baffeb2083356cf776008ea93725b983833d182786f6514232cadd0a',
}
TABLE4_CONFIGURATIONS = tuple(f'table4_{size}x{size}_k1' for size in (10, 20, 40))
TABLE5_CONFIGURATIONS = tuple(f'table5_40x40_k{k}' for k in (2, 4, 6, 8, 10))
PAPER_CONFIGURATIONS = TABLE4_CONFIGURATIONS + TABLE5_CONFIGURATIONS
EXTENDED_CONFIGURATIONS = TABLE4_CONFIGURATIONS + tuple(
    f'table5_40x40_k{k}' for k in range(1, 11))
GRID_MAP_SIZES = (10, 20, 40)
GRID_HUMAN_COUNTS = (1, 2, 4, 6, 8, 10)
GRID_LAYOUT_SEEDS = (20261107,)
GRID_LAYOUT_VERSION = 'uniform_component_without_replacement_v1'
GRID_MAX_HUMANS = 10
SCALED_MAP_SIZE = 50
SCALED_MAP_SIZES = (50, 100)
SCALED_MAP_VERSION = 'nearest_neighbor_endpoint_aligned_40_to_50_v1'
GRID_CONFIGURATIONS = tuple(
    f'grid_{size}x{size}_k{k}_l{seed}'
    for size in GRID_MAP_SIZES for seed in GRID_LAYOUT_SEEDS for k in GRID_HUMAN_COUNTS)


def _grid_parts(name):
    match = re.fullmatch(r'grid_(10|20|40)x\1_k([1-9]|10)_l(0|[1-9][0-9]*)', str(name))
    if match is None:
        return None
    size, humans, seed = map(int, match.groups())
    if seed >= 2**32:
        return None
    return size, humans, seed


def configuration_details(name):
    """Describe a canonical configuration without reading files or running code."""
    grid = _grid_parts(name)
    if grid is not None:
        size, humans, seed = grid
        return {
            'id': name, 'shape': [size, size], 'humans': humans,
            'horizon': 2*size, 'paper_table': None, 'paper_configuration': False,
            'benchmark_suite': 'grid', 'human_layout': 'generated_nested',
            'layout_seed': seed, 'layout_generation': GRID_LAYOUT_VERSION,
            'layout_max_humans': GRID_MAX_HUMANS, 'methods_in_paper': [],
            'comparison_methods': ['astar', 'mdp', 'dqn', 'rrt', 'mprl'],
        }
    scaled = re.fullmatch(r'scaled_(50|100)x\1_k([1-9]|10)', str(name))
    if scaled is not None:
        size, humans = map(int, scaled.groups())
        return {
            'id': name, 'shape': [size, size], 'humans': humans, 'horizon': 2 * size,
            'paper_table': None, 'paper_configuration': False,
            'benchmark_suite': 'scaled', 'human_layout': 'scaled_manuscript_first_k',
            'map_generation': f'nearest_neighbor_endpoint_aligned_40_to_{size}_v1',
            'base_map_size': 40,
            'methods_in_paper': [],
            'comparison_methods': ['astar', 'mdp', 'dqn', 'rrt', 'mprl'],
        }
    if name not in EXTENDED_CONFIGURATIONS:
        raise ValueError(f'Unknown benchmark configuration: {name!r}')
    table, dimension, count = name.split('_')
    size = int(dimension.split('x')[0])
    humans = int(count.removeprefix('k'))
    published = name in PAPER_CONFIGURATIONS
    return {
        'id': name,
        'shape': [size, size],
        'humans': humans,
        'horizon': 2 * size,
        'paper_table': int(table.removeprefix('table')) if published else None,
        'paper_configuration': published,
        'human_layout': 'single_crossing' if table == 'table4' else 'manuscript_first_k',
        'methods_in_paper': ['astar', 'mdp', 'dqn', 'rrt', 'mprl']
            if table == 'table4' else ['astar', 'mdp', 'rrt', 'mprl'],
    }


def select_configurations(suite='table5', humans=None, *, map_sizes=None, layout_seeds=None):
    """Select a published suite or a reproducible map-size × K extension.

    ``humans`` filters the grid and Table 5 tasks. Other suites use their declared
    configuration lists so a K=1 map-size scenario cannot disappear implicitly.
    """
    if suite not in ('table5', 'paper', 'extended', 'grid', 'scaled'):
        raise ValueError('Configuration suite must be table5, paper, extended, grid or scaled')
    if suite == 'scaled':
        if layout_seeds is not None:
            raise ValueError('Scaled maps retain the manuscript human pairs; no layout seed is used')
        sizes = [SCALED_MAP_SIZE] if map_sizes is None else list(map_sizes)
        if (not sizes or len(sizes) != len(set(sizes))
                or any(type(size) is not int or size not in SCALED_MAP_SIZES for size in sizes)):
            raise ValueError('Use distinct scaled map sizes from 50,100')
        counts = [10] if humans is None else list(humans)
        if (not counts or len(counts) != len(set(counts))
                or any(type(k) is not int or k not in range(1, 11) for k in counts)):
            raise ValueError('Use distinct human counts from 1 through 10')
        return [f'scaled_{size}x{size}_k{k}' for size in sizes for k in counts]
    if suite == 'grid':
        sizes = list(GRID_MAP_SIZES if map_sizes is None else map_sizes)
        counts = list(GRID_HUMAN_COUNTS if humans is None else humans)
        seeds = list(GRID_LAYOUT_SEEDS if layout_seeds is None else layout_seeds)
        if (not sizes or len(sizes) != len(set(sizes))
                or any(type(size) is not int or size not in GRID_MAP_SIZES for size in sizes)):
            raise ValueError('Use distinct grid map sizes from 10,20,40')
        if (not counts or len(counts) != len(set(counts))
                or any(type(k) is not int or k not in range(1, 11) for k in counts)):
            raise ValueError('Use distinct human counts from 1 through 10')
        if (not seeds or len(seeds) != len(set(seeds))
                or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)):
            raise ValueError('Use distinct uint32 layout seeds')
        return [f'grid_{size}x{size}_k{k}_l{seed}'
                for size in sizes for seed in seeds for k in counts]
    if map_sizes is not None or layout_seeds is not None:
        raise ValueError('Map and layout-seed selection is supported only for suite=grid')
    if suite != 'table5':
        if humans is not None:
            raise ValueError('Human-count filtering is supported only for suite=table5')
        return list(PAPER_CONFIGURATIONS if suite == 'paper' else EXTENDED_CONFIGURATIONS)
    counts = [2, 4, 6, 8, 10] if humans is None else list(humans)
    if (not counts or len(counts) != len(set(counts))
            or any(type(k) is not int or k not in range(1, 11) for k in counts)):
        raise ValueError('Use distinct human counts from 1 through 10')
    return [f'table5_40x40_k{k}' for k in counts]


def _map_path(size, source_dir=None):
    from .sources import source_path
    roles = {10: 'warehouse_map_10', 20: 'warehouse_map_20', 40: 'warehouse_map'}
    return source_path(roles[size], source_dir=source_dir)

def configuration_source(name, source_dir=None):
    """Return the verified map identity for recording in a run manifest."""
    details = configuration_details(name)
    size = details.get('base_map_size', details['shape'][0])
    path = _map_path(size, source_dir)
    relative = f'yaml/{size}x{size}.yaml'
    result = {
        'local_path': str(path), 'sha256': MAP_PINS[size], 'commit': MAP_COMMIT,
        'repository_path': relative,
        'source_url': f'https://github.com/GitAB2/Path_planning_mprl/blob/{MAP_COMMIT}/{relative}',
    }
    if details.get('map_generation'):
        result.update(generated=True, generation=details['map_generation'],
                      generated_shape=details['shape'], base_shape=[size, size])
    return result


def _read_map(path):
    # Only numeric tuples/lists are parsed. YAML tags and Python code are never
    # evaluated, and commented-out obstacle examples are excluded.
    agent_block, rest = path.read_text().split('humans:')
    human_block, map_block = rest.split('map:')

    def coordinate(block, key):
        found = re.search(rf'\b{key}:\s*(\[[^\]]+\])', block)
        if found is None:
            raise ValueError(f'Missing map coordinate: {key}')
        values = ast.literal_eval(found[1])
        if (not isinstance(values, list) or len(values) != 2
                or any(type(value) is not int for value in values)):
            raise ValueError(f'Invalid integer map coordinate: {key}')
        return tuple(values)

    blocks = re.split(r'human\d+:', human_block)[1:]
    obstacles = frozenset(tuple(ast.literal_eval(value)) for value in re.findall(
        r'^\s*- !!python/tuple\s*(\[[^\]]+\])', map_block, flags=re.M))
    return (coordinate(agent_block, 'start'), coordinate(agent_block, 'goal'),
            tuple(coordinate(block, 'start') for block in blocks),
            tuple(coordinate(block, 'goal') for block in blocks),
            coordinate(map_block, 'dimensions'), obstacles)


def _grid_humans(shape, obstacles, robot_start, robot_goal, seed):
    """Create ten distinct pairs once per map/seed; increasing K takes a prefix.

    Sampling is from the robot's connected component, with its endpoints
    excluded. The algorithm is independent of planner outcomes and consumes
    no global Python or NumPy random state.
    """
    height, width = shape
    allowed = {(x, y) for y in range(height) for x in range(width)
               if (x, y) not in obstacles}
    if robot_start not in allowed or robot_goal not in allowed:
        raise ValueError('Robot endpoints must be traversable for grid layouts')
    component, pending = {robot_start}, [robot_start]
    while pending:
        x, y = pending.pop()
        for point in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            if point in allowed and point not in component:
                component.add(point)
                pending.append(point)
    if robot_goal not in component:
        raise ValueError('Grid robot goal is disconnected from its start')
    candidates = sorted(component-{robot_start, robot_goal})
    needed = 2*GRID_MAX_HUMANS
    if len(candidates) < needed:
        raise ValueError('Grid map has too few connected cells for ten distinct human pairs')
    identity = f'{GRID_LAYOUT_VERSION}:{height}x{width}:{seed}'.encode()
    private_seed = int.from_bytes(hashlib.sha256(identity).digest(), 'big')
    selected = random.Random(private_seed).sample(candidates, needed)
    return tuple(selected[:GRID_MAX_HUMANS]), tuple(selected[GRID_MAX_HUMANS:])


def _scale_warehouse(source, target_size=SCALED_MAP_SIZE):
    """Enlarge the verified 40 map, retaining relative geometry and human pairs.

    Every new cell inherits its nearest old cell with grid endpoints aligned.
    Coordinates use the corresponding forward map. Enlargement maps each old
    coordinate to a new cell that maps back to it, so endpoints remain free.
    Integer half-up rounding makes the transformation platform-independent.
    """
    start, goal, starts, goals, shape, obstacles = source
    if shape != (40, 40):
        raise ValueError('Scaled warehouse requires the verified 40x40 source')
    if type(target_size) is not int or target_size not in SCALED_MAP_SIZES:
        raise ValueError('Scaled warehouse size must be 50 or 100')
    old_max, new_max = 39, target_size - 1
    forward = lambda value: (2 * value * new_max + old_max) // (2 * old_max)
    inverse = lambda value: (2 * value * old_max + new_max) // (2 * new_max)
    point = lambda p: (forward(p[0]), forward(p[1]))
    enlarged = frozenset((x, y) for y in range(target_size)
                        for x in range(target_size)
                        if (inverse(x), inverse(y)) in obstacles)
    return (point(start), point(goal), tuple(map(point, starts)),
            tuple(map(point, goals)), (target_size, target_size), enlarged)


def resolve_configuration(name, config=None, *, source_dir=None):
    """Build a frozen public problem with its scenario-specific deadline.

    Settings may override ``scenarios``, ``episodes`` and ``human_factor``.
    ``horizon_override`` explicitly changes a scenario's default deadline;
    a generic ``horizon`` setting is ignored to preserve map-size budgets.
    An explicit source directory must contain its pinned maps and is never
    silently replaced by a different cache.
    """
    config = config or {}
    if source_dir is None:
        source_dir = config.get('baseline_source_dir')
    details = configuration_details(name)
    source = _read_map(_map_path(details.get('base_map_size', details['shape'][0]), source_dir))
    if details.get('map_generation'):
        source = _scale_warehouse(source, details['shape'][0])
    start, goal, starts, goals, shape, obstacles = source
    if tuple(details['shape']) != shape:
        raise ValueError('Pinned map dimensions differ from benchmark configuration')
    if details['human_layout'] == 'generated_nested':
        starts, goals = _grid_humans(shape, obstacles, start, goal, details['layout_seed'])
        starts, goals = starts[:details['humans']], goals[:details['humans']]
    elif details['human_layout'] == 'single_crossing':
        starts, goals = ((shape[1] - 1, 0),), ((0, shape[0] - 1),)
    else:
        starts, goals = starts[:details['humans']], goals[:details['humans']]
    if len(starts) != details['humans'] or len(goals) != details['humans']:
        raise ValueError('Pinned map has too few human starts/goals')
    horizon = config.get('horizon_override')
    if horizon is None:
        horizon = details['horizon']
    return Problem(shape, obstacles, start, goal, starts, goals,
                   horizon=horizon, scenarios=config.get('scenarios', 2000),
                   episodes=config.get('episodes', 4000),
                   human_factor=config.get('human_factor', .1))
