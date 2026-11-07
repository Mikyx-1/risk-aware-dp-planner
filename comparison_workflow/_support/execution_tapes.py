"""Record source execution once and score fixed robot paths on its same future.

The source evaluator compares old/new *list indices* for swaps, even when the
human priority sort changes those indices. A tape retains both list order and
stable identity so that source and identity-corrected outcomes are available.
Capture is an execution/evaluation utility, not information for route selection.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExecutionTape:
    """Coordinates have shape (horizon+1, human ID column, xy).

    order stores stable-column indices in the simulator's list order. human_ids
    gives the corresponding original IDs, including when IDs are noncontiguous.
    """

    positions_by_id: np.ndarray
    order: np.ndarray
    human_ids: tuple[int, ...]

    @property
    def horizon(self) -> int:
        return len(self.positions_by_id)-1

    @property
    def pre_by_id(self) -> np.ndarray:
        return self.positions_by_id[:-1]

    @property
    def post_by_id(self) -> np.ndarray:
        return self.positions_by_id[1:]

    @property
    def pre_order(self) -> np.ndarray:
        return np.asarray(self.human_ids)[self.order[:-1]]

    @property
    def post_order(self) -> np.ndarray:
        return np.asarray(self.human_ids)[self.order[1:]]

    @property
    def ordered_positions(self) -> np.ndarray:
        return np.take_along_axis(self.positions_by_id, self.order[..., None], axis=1)

    @property
    def pre_list_positions(self) -> np.ndarray:
        return self.ordered_positions[:-1]

    @property
    def post_list_positions(self) -> np.ndarray:
        return self.ordered_positions[1:]


def capture_tape(simulator, horizon: int, *, clone_simulator=copy.deepcopy) -> ExecutionTape:
    """Clone/reset a source simulator and record `horizon` execution steps.

    Calls source reset() once, which preserves existing back_point values and
    human list order while resetting state/path from path[0]. The input simulator
    is not mutated. Source movement consumes the current global Python RNG;
    this function does not seed or restore either RNG. Callers own RNG save/
    restoration, as in run_paired.py. Future dynamics do not depend on the robot.
    """
    horizon = int(horizon)
    if horizon < 0:
        raise ValueError("horizon must be nonnegative")
    sim = clone_simulator(simulator)
    sim.reset()
    ids = tuple(sorted(agent.agent_id for agent in sim.agents))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Require a nonempty simulator with unique human IDs")
    columns = {identity: index for index, identity in enumerate(ids)}
    positions = np.empty((horizon+1, len(ids), 2), dtype=np.int32)
    orders = np.empty((horizon+1, len(ids)), dtype=np.int32)

    def record(time):
        for rank, agent in enumerate(sim.agents):
            column = columns[agent.agent_id]
            positions[time, column] = agent.state
            orders[time, rank] = column

    record(0)
    for time in range(1, horizon+1):
        sim._simulate_step()
        record(time)
    positions.setflags(write=False)
    orders.setflags(write=False)
    return ExecutionTape(positions, orders, ids)


def _outcome(vertex: np.ndarray, swap: np.ndarray, length: int,
             reached_goal: bool, *, unique_human_steps: bool = False) -> dict:
    """Keep event ordering and repeated reward subtraction exactly as source."""
    steps = []
    reward = length * (-0.1)
    if reached_goal:
        reward += 10
    for time in range(len(vertex)):
        for human in range(vertex.shape[1]):
            if vertex[time, human]:
                steps.append(time+1)
                reward -= 2
            if swap[time, human] and not (unique_human_steps and vertex[time, human]):
                steps.append(time+1)
                reward -= 2
    conflict = bool(steps)
    return {"conflicts": len(steps), "collision_steps": steps,
            "conflict": conflict, "reward": reward,
            "success": int(not conflict and reached_goal),
            "reached_goal": reached_goal}


def score_path(path, tape: ExecutionTape, goal) -> dict:
    """Score any nonempty robot path with at most tape.horizon transitions.

    source reproduces Evaluation_collision_with_human's counts, duplicated event
    times and floating-point reward updates. success additionally applies the
    released evaluation_mprl goal-reaching condition. corrected changes only
    swap identity matching; it retains the source's vertex-plus-swap event
    convention, including double events when robot and human both wait together.
    corrected_unique_human_steps combines such duplicate vertex/swap events.
    No path legality or goal completion is assumed, just as in the evaluator.
    """
    robot = np.asarray(path, dtype=np.int32)
    if robot.ndim != 2 or robot.shape[1] != 2 or not len(robot):
        raise ValueError("path must have nonempty shape (time, 2)")
    transitions = len(robot)-1
    if transitions > tape.horizon:
        raise ValueError("Robot path exceeds captured horizon")
    goal = np.asarray(goal)
    reached_goal = bool(np.array_equal(robot[-1], goal))
    previous = robot[:-1, None, :]
    current = robot[1:, None, :]
    pre_list = tape.pre_list_positions[:transitions]
    post_list = tape.post_list_positions[:transitions]
    vertex = np.all(post_list == current, axis=-1)
    source_swap = (np.all(post_list == previous, axis=-1)
                   & np.all(pre_list == current, axis=-1))
    source = _outcome(vertex, source_swap, len(robot), reached_goal)
    # Match both endpoints by the *post-step* human identity. Keeping post order
    # also keeps source-style event iteration order for the corrected result.
    pre_same_identity = np.take_along_axis(tape.pre_by_id[:transitions],
                                         tape.order[1:transitions+1, :, None], axis=1)
    corrected_swap = (np.all(post_list == previous, axis=-1)
                      & np.all(pre_same_identity == current, axis=-1))
    corrected = _outcome(vertex, corrected_swap, len(robot), reached_goal)
    unique = _outcome(vertex, corrected_swap, len(robot), reached_goal,
                      unique_human_steps=True)
    source_values = (source["conflicts"], source["collision_steps"], [], [],
                     source["conflict"], source["reward"])
    return {"source": source, "corrected": corrected,
            "corrected_unique_human_steps": unique,
            "source_values": source_values}
