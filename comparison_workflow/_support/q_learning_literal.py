"""Native acceleration of source Q-learning with NumPy's original RNG.

This reproduces the source's uncapped-until-goal episodes and finite-value
isclose/update semantics. It calls NumPy's own BitGenerator C functions under
its lock, preserving the RandomState MT19937 stream and Gaussian cache.
It does not modify the source agent or environment. NumPy legacy RandomState
and a standard source Env reward model are required; no looser RNG fallback.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


HERE=Path(__file__).resolve().parent
_KERNEL=None


def load_q_kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    source=HERE/"q_learning_literal_kernel.cpp"
    identity=source.read_bytes()+np.__version__.encode()+np.get_include().encode()
    digest=hashlib.sha256(identity).hexdigest()[:16]
    destination=Path(tempfile.gettempdir())/f"mprl_q_literal_{digest}.so"
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix="mprl_q_compile_") as folder:
            target=Path(folder)/"kernel.so"
            subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",
                            "-ffp-contract=off","-fno-fast-math","-I",np.get_include(),
                            str(source),"-o",str(target)],check=True,capture_output=True,text=True)
            target.replace(destination)
    library=ctypes.CDLL(str(destination))
    kernel=library.q_learning_literal
    i32=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    i64=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
    f64=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    kernel.argtypes=([ctypes.c_int]*5+[i32,f64]+[ctypes.c_double]*3+
                     [ctypes.c_void_p,f64,f64,i64,i32,ctypes.POINTER(ctypes.c_int32),
                      ctypes.POINTER(ctypes.c_uint64)])
    kernel.restype=ctypes.c_int
    kernel._library=library
    _KERNEL=kernel
    return kernel


@dataclass
class LiteralQResult:
    Q: dict
    reward_iteration: list[float]
    steps_per_episode: list[int]
    total_steps: int
    choice_uint32_draws: int
    setup_seconds: float
    kernel_seconds: float
    dictionary_conversion_seconds: float

    def source_values(self):
        return self.Q,self.reward_iteration


def q_learning_literal(agent,alpha=0.1,gamma=0.9,epsilon=0.4,start=None,goal=None,*,rng=np.random):
    """Return exact source Q/rewards plus diagnostic step counts.

    `agent` is an original QLearningAgent with its legal action cache. Rewards
    match the unmodified source Env:10 at env.goal and−0.1 otherwise. The source
    does not increment its t counter; this function intentionally has no episode
    step limit either. Call only on source-valid reachable tasks.

    `rng` must be np.random or a legacy RandomState. Private singleton/capsule
    access is version-specific and tested against the installed NumPy. Holding
    the BitGenerator lock prevents concurrent draws from that same RNG during
    this kernel call; other RNG consumers must not change state outside the call.
    """
    before=time.perf_counter()
    if not all(np.isfinite([alpha,gamma,epsilon])):
        raise ValueError("Prototype supports finite source parameters only")
    rng_object=np.random.mtrand._rand if rng is np.random else rng
    if not isinstance(rng_object,np.random.RandomState):
        raise TypeError("Exact source mode requires legacy NumPy RandomState")
    kernel=load_q_kernel()
    env=agent.env
    width,height=int(env.width),int(env.height)
    cells=width*height
    action_ids=list(agent.actions)
    actions=len(action_ids)
    if not 1<=actions<=4 or len(set(action_ids))!=actions:
        raise ValueError("Require one to four distinct source actions")
    transitions=np.full((cells,actions),-1,dtype=np.int32)
    rewards=np.zeros((cells,actions),dtype=np.float64)
    for state in env.able_state:
        index=state[1]*width+state[0]
        legal=agent.legal_actions_cache[state]
        for column,action in enumerate(action_ids):
            if action in legal:
                next_state=env.get_state_action_space(state,action)
                transitions[index,column]=next_state[1]*width+next_state[0]
                rewards[index,column]=10.0 if next_state in env.goal else -0.1
    start_index=start[1]*width+start[0]
    goal_index=goal[1]*width+goal[0]
    episodes=int(agent.n_episodes)
    q=np.zeros((cells,actions),dtype=np.float64)
    episode_rewards=np.empty(episodes,dtype=np.float64)
    episode_steps=np.empty(episodes,dtype=np.int64)
    visited=np.empty(cells,dtype=np.int32)
    created=ctypes.c_int32(0)
    raw_draws=ctypes.c_uint64(0)
    capsule_pointer=ctypes.pythonapi.PyCapsule_GetPointer
    capsule_pointer.argtypes=[ctypes.py_object,ctypes.c_char_p]
    capsule_pointer.restype=ctypes.c_void_p
    bit_generator=rng_object._bit_generator
    pointer=capsule_pointer(bit_generator.capsule,b"BitGenerator")
    setup=time.perf_counter()-before
    before=time.perf_counter()
    with bit_generator.lock:
        status=kernel(cells,actions,episodes,start_index,goal_index,transitions,rewards,
                      float(alpha),float(gamma),float(epsilon),pointer,q,episode_rewards,
                      episode_steps,visited,ctypes.byref(created),ctypes.byref(raw_draws))
    elapsed=time.perf_counter()-before
    if status:
        raise RuntimeError(f"Native source Q-learning failed,status{status}")
    before=time.perf_counter()
    table={}
    for index in visited[:created.value]:
        state=(int(index%width),int(index//width))
        table[state]={action:float(q[index,column]) for column,action in enumerate(action_ids)
                      if transitions[index,column]>=0}
    result=LiteralQResult(table,episode_rewards.tolist(),episode_steps.tolist(),
                          int(episode_steps.sum()),int(raw_draws.value),setup,elapsed,
                          time.perf_counter()-before)
    return result
