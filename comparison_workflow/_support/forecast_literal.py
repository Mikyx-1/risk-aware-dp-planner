"""Native sequential source-compatible human MC forecasts.

Preserves source back-point/priority carryover between scenarios, source branch
semantics, and the exact Python random.choices uniform stream and continuation.
Compilation requires g++; NumPy and Python are the only runtime dependencies.
No upstream code is modified and input simulator objects are not mutated.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import subprocess
import tempfile
import time

import numpy as np

from .forecast_fast import FastJointHumanForecaster, ForecastBatch


HERE = Path(__file__).resolve().parent
_FUNCTION = None
_BUILD_SECONDS = None


def load_kernel():
    global _FUNCTION, _BUILD_SECONDS
    if _FUNCTION is not None:
        return _FUNCTION, _BUILD_SECONDS
    source=HERE/"forecast_literal_kernel.cpp"
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    destination=Path(tempfile.gettempdir())/f"mprl_forecast_literal_{digest}.so"
    before=time.perf_counter()
    if not destination.exists():
        # Unique temporary output avoids exposing a partly written shared object.
        with tempfile.TemporaryDirectory(prefix="mprl_compile_") as folder:
            output=Path(folder)/"kernel.so"
            subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",
                            "-ffp-contract=off",str(source),"-o",str(output)],check=True,
                           capture_output=True,text=True)
            output.replace(destination)
    _BUILD_SECONDS=time.perf_counter()-before
    library=ctypes.CDLL(str(destination))
    function=library.simulate_literal
    i32=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    f64=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    u32=np.ctypeslib.ndpointer(dtype=np.uint32,flags="C_CONTIGUOUS")
    function.argtypes=([ctypes.c_int]*5+[i32,i32,f64,i32,i32,i32,i32,u32,
                        ctypes.c_int64,i32,i32,i32,ctypes.POINTER(ctypes.c_int64)])
    function.restype=ctypes.c_int
    function._library=library
    _FUNCTION=function
    return function,_BUILD_SECONDS


@dataclass
class LiteralForecastBatch(ForecastBatch):
    goals: np.ndarray
    human_ids: tuple[int,...]
    consumed_uniforms: int
    kernel_seconds: float
    uniform_generation_seconds: float
    rng_restore_seconds: float

    def source_flat_paths(self) -> list[list[tuple[int,int]]]:
        """Reproduce simulate()'s final-list order and its T vs T+1 padding."""
        horizon=self.cells.shape[1]-1
        result=[]
        for scenario in range(len(self.cells)):
            for human in self.order[scenario,-1]:
                cells=self.cells[scenario,:,human]
                hits=np.flatnonzero(cells==self.goals[human])
                raw_length=int(hits[0])+1 if len(hits) else horizon+1
                path=[(int(c%self.width),int(c//self.width)) for c in cells[:raw_length]]
                if len(path)<horizon:
                    path.extend([path[-1]]*(horizon-len(path)))
                result.append(path)
        return result

    def source_risk_dense(self) -> np.ndarray:
        """Exact source RiskCalculator densities, including absent final goals."""
        scenarios,times,humans=self.cells.shape
        grid_size=self.width*self.height
        output=np.zeros((times,grid_size),dtype=np.float64)
        for time_index in range(times):
            cells=self.cells[:,time_index]
            if time_index==times-1 and time_index>0:
                # Paths reaching goal before final time have at most T states
                # after source padding, and hence no occupancy entry at time T.
                early_goal=(self.cells[:,:-1]==self.goals).any(axis=1)
                cells=cells[~early_goal]
            output[time_index]=np.bincount(cells.ravel(),minlength=grid_size)/scenarios
        return output


class LiteralSourceForecaster(FastJointHumanForecaster):
    def simulate(self,scenarios=2000,steps=80,*,rng=random,
                 initial_back_points=None,initial_order=None,human_ids=None):
        """Sequential source simulate law and RNG, without mutating a source sim.

        `rng` can be Python's global random module or a random.Random object.
        Its MT19937 state is transferred to the native kernel, which generates
        only consumed choices and returns the exact continuation. The Gaussian
        cache and NumPy RNG are untouched.
        """
        scenarios,steps=int(scenarios),int(steps)
        if scenarios<1 or steps<0:
            raise ValueError("Require positive scenarios and nonnegative steps")
        function,_=load_kernel()
        back=np.full(self.humans,-1,dtype=np.int32) if initial_back_points is None else np.asarray(initial_back_points,dtype=np.int32)
        order=np.arange(self.humans,dtype=np.int32) if initial_order is None else np.asarray(initial_order,dtype=np.int32)
        if back.shape!=(self.humans,) or order.shape!=(self.humans,):
            raise ValueError("Source carryover starts from one hidden-state vector")
        if np.any(np.sort(order)!=np.arange(self.humans)):
            raise ValueError("Initial order must permute human columns")
        back=np.ascontiguousarray(back)
        order=np.ascontiguousarray(order)
        factors=np.full(self.humans,self.factor,dtype=np.float64)
        cells=np.empty((scenarios,steps+1,self.humans),dtype=np.int32)
        orders=np.empty_like(cells)
        back_after=np.empty((scenarios,self.humans),dtype=np.int32)
        uniform_count=scenarios*steps*self.humans
        saved=rng.getstate()
        if (not isinstance(saved,tuple) or len(saved)!=3 or saved[0]!=3
                or not isinstance(saved[1],tuple) or len(saved[1])!=625
                or any(not isinstance(v,int) or not 0<=v<=0xffffffff for v in saved[1][:-1])
                or not isinstance(saved[1][-1],int) or not 0<=saved[1][-1]<=624):
            raise ValueError("Require Python MT19937 state version 3")
        mt_state=np.asarray(saved[1],dtype=np.uint32)
        consumed=ctypes.c_int64(0)
        before=time.perf_counter()
        status=function(scenarios,steps,self.humans,self.grid_size,self.width,
                        self.starts,self.goals,factors,self.neighbors,
                        np.ascontiguousarray(self.degree,dtype=np.int32),back,order,
                        mt_state,uniform_count,cells,orders,back_after,ctypes.byref(consumed))
        kernel_seconds=time.perf_counter()-before
        if status:
            rng.setstate(saved)
            raise RuntimeError(f"Native source forecast failed, status {status}")
        before=time.perf_counter()
        rng.setstate((saved[0],tuple(map(int,mt_state)),saved[2]))
        restore_seconds=time.perf_counter()-before
        return LiteralForecastBatch(cells,orders,back_after,self.width,self.height,
                                    self.goals.copy(),tuple(range(self.humans)) if human_ids is None else tuple(human_ids),
                                    consumed.value,kernel_seconds,0.,restore_seconds)


def forecast_literal(simulator,num_sims=2000,steps=None,*,rng=random):
    """Forecast from arbitrary current source state, preserving reset quirks.

    Source simulate() resets each state/path from path[0], while retaining
    back_point and current list order. This wrapper reads those initial values;
    it leaves simulator unchanged and advances the supplied RNG exactly.
    """
    agents=sorted(simulator.agents,key=lambda agent:agent.agent_id)
    ids=tuple(agent.agent_id for agent in agents)
    if len(set(ids))!=len(ids):
        raise ValueError("Human IDs must be unique")
    index={identity:column for column,identity in enumerate(ids)}
    factors=[agent.factor for agent in agents]
    if not all(value==factors[0] for value in factors):
        raise ValueError("Prototype currently requires equal human factors")
    env=simulator.env
    model=LiteralSourceForecaster((env.height,env.width),env.obstacles,
                                 [agent.path[0] for agent in agents],
                                 [agent.goal for agent in agents],factors[0])
    back=[-1 if agent.back_point is None else agent.back_point[1]*env.width+agent.back_point[0]
          for agent in agents]
    order=[index[agent.agent_id] for agent in simulator.agents]
    return model.simulate(num_sims,simulator.steps_per_sim if steps is None else steps,
                          rng=rng,initial_back_points=back,initial_order=order,human_ids=ids)
