"""Exact native acceleration of the recovered human-aware tabular MDP.

The source's training work and random streams are unchanged. Human identity
mixing in its reward, hidden memory across episode resets, stable priority
order, and the original floating-point accumulation order are retained.
"""
from __future__ import annotations

from collections import defaultdict
import ctypes
import hashlib
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
_KERNEL = None


def prepare():
    """Compile/load the source-equivalent kernel without consuming randomness."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    source = HERE/'mdp_acceleration_kernel.cpp'
    identity = source.read_bytes()+np.__version__.encode()+np.get_include().encode()
    digest = hashlib.sha256(identity).hexdigest()[:20]
    destination = Path(tempfile.gettempdir())/f'comparison_mdp_{digest}.so'
    if not destination.is_file():
        with tempfile.TemporaryDirectory(prefix='comparison_mdp_compile_') as folder:
            output = Path(folder)/'kernel.so'
            subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC',
                            '-ffp-contract=off', '-fno-fast-math', '-I', np.get_include(),
                            str(source), '-o', str(output)], check=True,
                           capture_output=True, text=True)
            output.replace(destination)
    library = ctypes.PyDLL(str(destination))
    kernel = library.mdp_learning_literal
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags='C_CONTIGUOUS')
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    pi32 = ctypes.POINTER(ctypes.c_int32)
    pi64 = ctypes.POINTER(ctypes.c_int64)
    kernel.argtypes = ([ctypes.c_int]*6 + [i32]*5+[f64]+[i32]*2
                       + [ctypes.c_double]*3 + [ctypes.c_void_p,u32,f64,f64,i32,pi32]
                       + [i32]*6 + [ctypes.POINTER(pi32),i64,pi64,pi64])
    kernel.restype = ctypes.c_int
    library.mdp_free_paths.argtypes = [pi32]
    library.mdp_free_paths.restype = None
    kernel._library = library
    _KERNEL = kernel
    return kernel


def _coordinate(point, width, height, allowed):
    if (len(point) != 2 or any(isinstance(value, (bool, np.bool_))
                            or not isinstance(value, (int, np.integer)) for value in point)
            or not (0 <= point[0] < width and 0 <= point[1] < height)
            or tuple(point) not in allowed):
        raise ValueError('Native MDP coordinates must be traversable integer grid points')
    return int(point[1])*width+int(point[0])


def train_mdp(agent, humans, alpha=.1, gamma=.9, epsilon=.4, start=None, goal=None):
    """Return the original source Q/rewards and reproduce its live side effects.

    Supports the recovered Env, canonical action order, Python MT19937 and
    NumPy legacy RandomState used by the comparison. Unsupported semantics are
    rejected instead of silently approximated. Training remains uncapped until
    the robot reaches its goal, exactly as in the author implementation.
    """
    if not all(np.isfinite([alpha,gamma,epsilon])) or not 0 <= epsilon <= 1:
        raise ValueError('Native MDP requires finite parameters and epsilon in [0,1]')
    env = agent.env
    if humans.env is not env or any(h.env is not env for h in humans.agents):
        raise ValueError('MDP and human simulator must use the same source environment')
    width, height = int(env.width), int(env.height)
    cells = width*height
    if width < 1 or height < 1 or list(agent.actions) != list(range(4)):
        raise ValueError('Native MDP requires the canonical four-action source grid')
    allowed = set(env.able_state)
    start_index = _coordinate(start, width, height, allowed)
    goal_index = _coordinate(goal, width, height, allowed)
    if list(env.goal) != [tuple(goal)]:
        raise ValueError('Native MDP requires the original single-goal reward model')
    episodes = int(agent.n_episodes)
    if episodes < 0 or episodes != agent.n_episodes:
        raise ValueError('Native MDP requires a nonnegative integer episode count')
    if not episodes:
        return defaultdict(lambda: {}), []
    agents = list(humans.agents)
    count = len(agents)
    if not count or len({h.agent_id for h in agents}) != count:
        raise ValueError('Native MDP requires nonempty humans with distinct identities')
    # Axis follows the incoming live list; stable priority order is explicit.
    encode = lambda point: _coordinate(point,width,height,allowed)
    starts = np.asarray([encode(h.path[0]) for h in agents], np.int32)
    goals = np.asarray([encode(h.goal) for h in agents], np.int32)
    factors = np.asarray([h.factor for h in agents], np.float64)
    if np.any(~np.isfinite(factors)) or np.any((factors < 0) | (factors > .25)):
        raise ValueError('Native MDP requires valid source human probability factors')
    back = np.asarray([-1 if h.back_point is None else encode(h.back_point) for h in agents],np.int32)
    order = np.arange(count,dtype=np.int32)
    transitions = np.full((cells,4),-1,np.int32)
    neighbors = np.full((cells,5),cells,np.int32)
    degree = np.zeros(cells,np.int32)
    for point in allowed:
        index = encode(point)
        legal = agent.legal_actions_cache[point]
        expected = [action for action in range(4)
                    if tuple(env.get_state_action_space(point,action)) in allowed]
        if list(legal) != expected:
            raise ValueError('Native MDP requires canonical source legal-action order')
        for action in legal:
            next_point,reward = env.step(point,action,'train')
            if reward != (10 if tuple(next_point) == tuple(goal) else -.1):
                raise ValueError('Native MDP requires the original source reward model')
            transitions[index,action] = encode(next_point)
        adjacent = list(env.get_legal_neighbors_human(point))
        if len(adjacent) > 5 or len(set(adjacent)) != len(adjacent):
            raise ValueError('Native MDP requires distinct source human neighbors')
        neighbors[index,:len(adjacent)] = [encode(p) for p in adjacent]
        degree[index] = len(adjacent)
    for human in agents:
        for point,adjacent in human.neighbors_cache.items():
            index = encode(point)
            if list(adjacent) != [
                    (int(cell)%width,int(cell)//width)
                    for cell in neighbors[index,:degree[index]]]:
                raise ValueError('Native MDP requires unmodified source human neighbor caches')
    py_state = random.getstate()
    if py_state[0] != 3 or len(py_state[1]) != 625:
        raise ValueError('Native MDP requires the Python MT19937 state layout')
    python_words = np.asarray(py_state[1],np.uint32)
    q = np.zeros((cells,4),np.float64)
    rewards = np.empty(episodes,np.float64)
    visited = np.empty(cells,np.int32)
    created = ctypes.c_int32(0)
    final_states = np.empty(count,np.int32)
    final_back = np.empty(count,np.int32)
    final_order = np.empty(count,np.int32)
    final_degrees = np.asarray([h.num_neighbors for h in agents],np.int32)
    cache_order = np.empty((count,cells),np.int32)
    cache_count = np.zeros(count,np.int32)
    path_pointer = ctypes.POINTER(ctypes.c_int32)()
    path_lengths = np.empty(count,np.int64)
    total_steps, conflicts = ctypes.c_int64(0),ctypes.c_int64(0)
    rng = np.random.mtrand._rand
    bit_generator = rng._bit_generator
    capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    capsule_pointer.argtypes = [ctypes.py_object,ctypes.c_char_p]
    capsule_pointer.restype = ctypes.c_void_p
    pointer = capsule_pointer(bit_generator.capsule,b'BitGenerator')
    kernel = prepare()
    with bit_generator.lock:
        status = kernel(cells,width,count,episodes,start_index,goal_index,
                        transitions,neighbors,degree,starts,goals,factors,back,order,
                        float(alpha),float(gamma),float(epsilon),pointer,python_words,
                        q,rewards,visited,ctypes.byref(created),final_states,final_back,
                        final_order,final_degrees,cache_order,cache_count,
                        ctypes.byref(path_pointer),path_lengths,ctypes.byref(total_steps),
                        ctypes.byref(conflicts))
    if status:
        raise RuntimeError(f'Native source MDP failed, status {status}')
    random.setstate((py_state[0],tuple(map(int,python_words)),py_state[2]))
    decode = lambda value: (int(value)%width,int(value)//width)
    try:
        flat = np.ctypeslib.as_array(path_pointer,shape=(int(path_lengths.sum()),))
        offset = 0
        for column,human in enumerate(agents):
            length = int(path_lengths[column])
            human.path = [decode(c) for c in flat[offset:offset+length]]
            offset += length
            human.state = decode(final_states[column])
            human.back_point = None if final_back[column] < 0 else decode(final_back[column])
            human.num_neighbors = int(final_degrees[column])
            for cell in cache_order[column,:cache_count[column]]:
                point = decode(cell)
                if point not in human.neighbors_cache:
                    human.neighbors_cache[point] = env.get_legal_neighbors_human(point)
        humans.agents[:] = [agents[int(index)] for index in final_order]
        humans.conflict_count += int(conflicts.value)
    finally:
        kernel._library.mdp_free_paths(path_pointer)
    table = defaultdict(lambda: {})
    for index in visited[:created.value]:
        point = decode(index)
        table[point] = {action:float(q[index,action])
                        for action in agent.legal_actions_cache[point]}
    return table,rewards.tolist()
