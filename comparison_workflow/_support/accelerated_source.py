"""Faithful acceleration adapters for the released MPRL reference pipeline.

These adapters change implementation speed, not the reference algorithm. They
must pass complete-stage and whole-pipeline source parity before use in a new
quality experiment. The original source files and earlier frozen runners stay
untouched. This is experimental code for the validated map/configuration.
"""
from collections import defaultdict
from dataclasses import dataclass
from types import FunctionType, SimpleNamespace

import numpy as np

from .forecast_literal import forecast_literal
from .candidate_cache import install_candidate_cache
from .q_learning_literal import q_learning_literal
from .sim_fast import geometric_filter


@dataclass
class NativeForecastPaths:
    batch: object
    final_paths: list
    _flat: object = None

    def source_flat_paths(self):
        if self._flat is None:
            self._flat=self.batch.source_flat_paths()
            self._flat[-len(self.final_paths):]=self.final_paths
        return self._flat

    def __len__(self):
        return len(self.batch.cells)*len(self.final_paths)

    def __iter__(self):
        return iter(self.source_flat_paths())

    def __getitem__(self,index):
        return self.source_flat_paths()[index]


def apply_source_forecast_state(simulator,batch):
    """Apply source simulate()'s final side effects, including live path aliases."""
    agents={a.agent_id:a for a in simulator.agents}
    ids=batch.human_ids
    horizon=batch.cells.shape[1]-1
    # Cache contents are deterministic, but restore them too so a future source
    # evaluator performs the same lookups with the same final simulator state.
    if horizon:
        for column,identity in enumerate(ids):
            human=agents[identity]
            for encoded in np.unique(batch.cells[:,:-1,column]):
                point=(int(encoded%batch.width),int(encoded//batch.width))
                if point not in human.neighbors_cache:
                    human.neighbors_cache[point]=human.env.get_legal_neighbors_human(point)
    final_paths=[]
    final_order=batch.order[-1,-1]
    for column in final_order:
        column=int(column)
        human=agents[ids[column]]
        states=batch.cells[-1,:,column]
        hits=np.flatnonzero(states==batch.goals[column])
        raw_length=int(hits[0])+1 if len(hits) else horizon+1
        path=[(int(c%batch.width),int(c//batch.width)) for c in states[:raw_length]]
        if len(path)<horizon:
            path.extend([path[-1]]*(horizon-len(path)))
        human.path=path
        c=int(states[-1]);human.state=(c%batch.width,c//batch.width)
        back=int(batch.final_back_points[-1,column])
        human.back_point=None if back<0 else (back%batch.width,back//batch.width)
        if horizon:
            previous=int(states[-2])
            point=(previous%batch.width,previous//batch.width)
            human.num_neighbors=len(human.neighbors_cache[point])
        final_paths.append(path)
    simulator.agents[:]=[agents[ids[int(c)]] for c in final_order]
    # Source counts each human with any co-located peer once after each step.
    # These counters do not affect movement, but their state is retained.
    if horizon:
        sorted_cells=np.sort(batch.cells[:,1:,:],axis=2)
        equal=sorted_cells[:,:,1:]==sorted_cells[:,:,:-1]
        involved=np.zeros(sorted_cells.shape,dtype=bool)
        involved[:,:,1:]|=equal
        involved[:,:,:-1]|=equal
        simulator.conflict_count+=int(involved.sum())
    return final_paths


class AcceleratedSource:
    """Install adapters into a freshly loaded, isolated source namespace."""
    def __init__(self,namespace):
        self.namespace=namespace
        self.latest_forecast=None
        self.latest_q=None
        self.install()

    def install(self):
        namespace=self.namespace
        controller=self
        # The source snapshots candidate dictionaries with deepcopy. Their keys
        # and action sequences are immutable tuples; metadata dictionaries are
        # read only throughout generation. Only the outer work queue is cleared
        # or updated, so an outer copy has exactly the same observable behavior.
        # Give just this method its own globals to leave every other source
        # deepcopy (notably simulator/execution copies) unchanged.
        generator=namespace['MultiPathGenerator']
        generate=generator.generate_paths
        generator.generate_paths=FunctionType(generate.__code__,
            {**generate.__globals__, 'copy': SimpleNamespace(deepcopy=dict.copy)},
            generate.__name__, generate.__defaults__, generate.__closure__)
        install_candidate_cache(generator)
        def learn(agent,alpha=.1,gamma=.9,epsilon=.4,start=None,goal=None):
            result=q_learning_literal(agent,alpha,gamma,epsilon,start,goal)
            controller.latest_q=result
            return result.source_values()
        namespace['MPRLQLearningAgent'].q_learning=learn
        namespace['SIM']=geometric_filter

        def simulate(simulator,num_sims=2000):
            batch=forecast_literal(simulator,num_sims=num_sims)
            final=apply_source_forecast_state(simulator,batch)
            handle=NativeForecastPaths(batch,final)
            controller.latest_forecast=handle
            return handle
        namespace['MultiHumanSimulator'].simulate=simulate

        original_risk=namespace['RiskCalculator'].calculate_risk
        def risk(calculator,env):
            if not isinstance(calculator.all_paths,NativeForecastPaths):
                return original_risk(calculator,env)
            if calculator.show:
                handle=calculator.all_paths
                calculator.all_paths=handle.source_flat_paths()
                try:
                    return original_risk(calculator,env)
                finally:
                    calculator.all_paths=handle
            handle=calculator.all_paths
            if calculator.num_sims!=len(handle.batch.cells):
                raise ValueError('Risk scenario count differs from native forecasts')
            if calculator.total_steps!=handle.batch.cells.shape[1]:
                raise ValueError('Risk horizon differs from native forecasts')
            dense=handle.batch.source_risk_dense()
            result=defaultdict(lambda:defaultdict(float))
            for t,row in enumerate(dense):
                for cell in np.flatnonzero(row):
                    result[t][(int(cell%env.width),int(cell//env.width))]=float(row[cell])
            return result
        namespace['RiskCalculator'].calculate_risk=risk
