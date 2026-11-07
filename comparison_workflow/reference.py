"""Portable, source-equivalent MPRL reference adapter for the comparison CLI.

The authors' files are loaded from the verified external source cache. This
module contains only first-party loading, acceleration and observation hooks;
it does not bundle the paper, its map, or any author implementation.
"""
from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from functools import lru_cache
import copy
import hashlib
import math
from pathlib import Path
import random
import re
import time
import typing

import numpy as np

from ._support.accelerated_source import AcceleratedSource

SOURCE = CONFIG = MAP = ACCEL = CONTEXT = MODE = None
SOURCE_DIR = None
MPRL_ROLES = ('mprl_environment', 'mprl_agent', 'mprl_paths', 'mprl_main')


def mprl_metadata(variant='released'):
    """Keep algorithm identity separate from verified upstream source identity."""
    if variant not in ('released', 'repaired'):
        raise ValueError('MPRL variant must be released or repaired')
    repaired = variant == 'repaired'
    return {'variant': variant, 'label': 'MPRL (repaired)' if repaired else 'MPRL',
        'source_equivalent': not repaired,
        'world_protocol': ('independent_rng_source_carryover_v1' if repaired
                           else 'released_source_rng_carryover_v1'),
        'numeric_paper_reproduction_claim': False}


@lru_cache(maxsize=32)
def _compiled_definitions(filename, contents):
    tree=ast.parse(contents, filename=filename)
    tree.body=[node for node in tree.body
               if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    return compile(tree, filename, 'exec')


def load_definitions(source_dir=None):
    """Load unchanged author definitions while omitting GUI/import-time CLIs."""
    from .sources import source_path

    namespace = dict(vars(typing))
    namespace.update(np=np, copy=copy, random=random, math=math, time=time,
        Counter=Counter, defaultdict=defaultdict, ABC=ABC,
        abstractmethod=abstractmethod, tqdm=lambda value, **kwargs: value)
    for role in MPRL_ROLES:
        path = source_path(role, source_dir=source_dir)
        # source_path verifies the pinned bytes on every load. Reuse only
        # immutable compiled code; execution creates isolated classes/globals.
        exec(_compiled_definitions(str(path), path.read_bytes()), namespace)
        if role == 'mprl_agent':
            namespace['MPRLQLearningAgent'] = namespace['QLearningAgent']
    return namespace


def read_map(source_dir=None):
    """Parse the pinned manuscript-order warehouse without requiring PyYAML."""
    from .sources import source_path

    path = source_path('warehouse_map', source_dir=source_dir)
    text = path.read_text()
    agent_block, rest = text.split('humans:')
    human_block, map_block = rest.split('map:')

    def coordinate(block, name):
        found = re.search(rf'\b{name}:\s*(\[[^\]]+\])', block)
        if found is None:
            raise ValueError(f'Missing warehouse coordinate: {name}')
        return tuple(ast.literal_eval(found[1]))

    humans = re.split(r'human\d+:', human_block)[1:]
    obstacles = {tuple(ast.literal_eval(value)) for value in re.findall(
        r'^\s*- !!python/tuple\s*(\[[^\]]+\])', text, flags=re.M)}
    return (coordinate(agent_block, 'start'), coordinate(agent_block, 'goal'),
        [coordinate(block, 'start') for block in humans],
        [coordinate(block, 'goal') for block in humans],
        coordinate(map_block, 'dimensions'), obstacles)


def initialize(mode='workflow', source_dir=None, *, mprl_variant='released',
               problem=None, context=None):
    """Load pinned definitions, then install the explicitly selected variant."""
    global SOURCE, CONFIG, MAP, ACCEL, MODE, SOURCE_DIR
    metadata = mprl_metadata(mprl_variant)
    MODE, SOURCE_DIR = mode, source_dir
    SOURCE = load_definitions(source_dir)
    SOURCE['time'] = time
    CONFIG = MAP = None  # The engine supplies the selected public problem.
    ACCEL = AcceleratedSource(SOURCE)
    if not metadata['source_equivalent']:
        if problem is None or context is None:
            raise ValueError('Repaired MPRL requires a problem and trial context')
        from .mprl_repaired import install
        install(SOURCE, problem, context)
    generator = SOURCE['MultiPathGenerator']
    generate = generator.generate_paths

    def capture_candidates(self, *args, **kwargs):
        before = time.perf_counter()
        result = generate(self, *args, **kwargs)
        CONTEXT['phases']['generation'] = time.perf_counter()-before
        CONTEXT['candidates'] = [list(path) for path in result]
        return result

    generator.generate_paths = capture_candidates
    simulate = SOURCE['MultiHumanSimulator'].simulate

    def timed_simulate(self, *args, **kwargs):
        before = time.perf_counter()
        result = simulate(self, *args, **kwargs)
        CONTEXT['phases']['forecasting_with_state_propagation'] = time.perf_counter()-before
        return result

    SOURCE['MultiHumanSimulator'].simulate = timed_simulate


def implementation_hashes(source_dir=None):
    """Absolute-path source identities, including loaded external author files."""
    from .sources import source_path

    folder = Path(__file__).resolve().parent
    files = [Path(__file__)]
    files.extend(path for path in (folder/'_support').iterdir()
                 if path.suffix in ('.py', '.cpp'))
    files.extend(source_path(role, source_dir=source_dir)
                 for role in (*MPRL_ROLES, 'warehouse_map'))
    return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}
