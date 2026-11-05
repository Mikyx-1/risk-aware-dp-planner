"""Batched joint human-motion simulation for the released MPRL move rules.

Scenarios are independent fresh simulator trajectories by default. Within each
scenario this preserves the released neighbor-overlap exclusion, stable degree
priority, goal priority, stochastic weights, and back-point update rules.
It does not preserve Python's RNG sequence or the upstream simulate() bug that
carries back points and sort order between ostensibly separate scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class ForecastBatch:
    """Cells and orders have shape (scenario, time including zero, human ID)."""

    cells: np.ndarray
    order: np.ndarray
    final_back_points: np.ndarray
    width: int
    height: int

    def coordinates(self) -> np.ndarray:
        return np.stack((self.cells % self.width, self.cells // self.width), axis=-1)

    def ordered_cells(self) -> np.ndarray:
        """Positions in simulator list order, for auditing its index-based evaluator."""
        return np.take_along_axis(self.cells, self.order, axis=2)


class FastJointHumanForecaster:
    def __init__(self, size: tuple[int, int], obstacles: Iterable[tuple[int, int]],
                 human_starts: Iterable[tuple[int, int]],
                 human_goals: Iterable[tuple[int, int]], factor: float = 0.1):
        self.height, self.width = map(int, size)
        self.grid_size = self.width * self.height
        self.human_starts = np.asarray(list(human_starts), dtype=np.int32)
        self.human_goals = np.asarray(list(human_goals), dtype=np.int32)
        if self.human_starts.shape != self.human_goals.shape or self.human_starts.ndim != 2 or self.human_starts.shape[1] != 2:
            raise ValueError("Starts and goals must have matching (human, 2) shapes.")
        self.humans = len(self.human_starts)
        if not self.humans:
            raise ValueError("At least one human is required.")
        if not 0 <= factor <= 0.25:
            raise ValueError("factor must keep all released five-neighbor weights nonnegative.")
        self.factor = float(factor)
        self.legal = np.ones(self.grid_size + 1, dtype=bool)
        self.legal[-1] = False
        for x, y in obstacles:
            self.legal[int(y) * self.width + int(x)] = False
        self.starts = self._encode(self.human_starts)
        self.goals = self._encode(self.human_goals)
        if not np.all(self.legal[self.starts]) or not np.all(self.legal[self.goals]):
            raise ValueError("Human starts and goals must be traversable.")
        # Preserve upstream candidate order: wait, right, left, down, up.
        self.neighbors = np.full((self.grid_size + 1, 5), self.grid_size, dtype=np.int32)
        for cell in np.flatnonzero(self.legal):
            x, y = cell % self.width, cell // self.width
            for action, (dx, dy) in enumerate(((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height and self.legal[ny*self.width+nx]:
                    self.neighbors[cell, action] = ny * self.width + nx
        self.degree = np.sum(self.neighbors < self.grid_size, axis=1)
        grid = np.arange(self.grid_size + 1)
        gx, gy = self.human_goals.T
        self.distance = (np.abs(gx[:, None] - grid[None, :] % self.width)
                         + np.abs(gy[:, None] - grid[None, :] // self.width))

    def _encode(self, coordinates: np.ndarray) -> np.ndarray:
        if np.any(coordinates[:, 0] < 0) or np.any(coordinates[:, 0] >= self.width) or np.any(coordinates[:, 1] < 0) or np.any(coordinates[:, 1] >= self.height):
            raise ValueError("Coordinate outside grid.")
        return (coordinates[:, 1] * self.width + coordinates[:, 0]).astype(np.int32)

    def simulate(self, scenarios: int = 2000, steps: int = 80, *, seed: int | None = None,
                 uniforms: np.ndarray | None = None,
                 initial_back_points: np.ndarray | None = None,
                 initial_order: np.ndarray | None = None) -> ForecastBatch:
        """Generate joint trajectories, with independent fresh hidden states.

        Optional uniforms have shape (scenarios, steps, humans); unused uniforms
        in deterministic branches do not affect results. Initial back points are
        encoded cells, with -1 meaning None. They and initial order can have shape
        (humans,) or (scenarios, humans). These expose source hidden-state tests.
        """
        scenarios, steps = int(scenarios), int(steps)
        if scenarios < 1 or steps < 0:
            raise ValueError("Require positive scenarios and nonnegative steps.")
        if uniforms is None:
            uniforms = np.random.default_rng(seed).random((scenarios, steps, self.humans))
        else:
            uniforms = np.asarray(uniforms)
            if uniforms.shape != (scenarios, steps, self.humans) or np.any((uniforms < 0) | (uniforms >= 1)):
                raise ValueError("uniforms must have shape (scenarios,steps,humans) and values in [0,1).")
        state = np.broadcast_to(self.starts, (scenarios, self.humans)).copy()
        back = np.full_like(state, -1) if initial_back_points is None else np.broadcast_to(initial_back_points, state.shape).astype(np.int32).copy()
        order = np.broadcast_to(np.arange(self.humans), state.shape).copy() if initial_order is None else np.broadcast_to(initial_order, state.shape).astype(np.int32).copy()
        if np.any(np.sort(order, axis=1) != np.arange(self.humans)):
            raise ValueError("Each initial order must be a permutation of human IDs.")
        cells = np.empty((scenarios, steps + 1, self.humans), dtype=np.int32)
        orders = np.empty_like(cells)
        cells[:, 0] = state
        orders[:, 0] = order
        rows = np.arange(scenarios)
        counts = np.zeros((scenarios, self.grid_size + 1), dtype=np.uint16)
        for time in range(steps):
            all_neighbors = self.neighbors[state]
            counts.fill(0)
            np.add.at(counts, (rows[:, None, None], all_neighbors), 1)
            occupied = counts > 1
            # The sentinel's occupancy is irrelevant because it is always masked.
            degrees = np.take_along_axis(self.degree[state], order, axis=1)
            rank = np.argsort(-degrees, axis=1, kind="stable")
            order = np.take_along_axis(order, rank, axis=1)
            for priority in range(self.humans):
                human = order[:, priority]
                current = state[rows, human]
                previous = back[rows, human]
                goal = self.goals[human]
                candidates = self.neighbors[current]
                allowed = (candidates < self.grid_size) & ~occupied[rows[:, None], candidates]
                active = current != goal
                goal_priority = active & np.any(allowed & (candidates == goal[:, None]), axis=1)
                count = allowed.sum(axis=1)
                checked = allowed & (candidates != current[:, None]) & (candidates != previous[:, None])
                random_move = active & ~goal_priority & (count > 1) & np.any(checked, axis=1)
                backtrack = active & ~goal_priority & (count > 1) & ~np.any(checked, axis=1)
                chosen = current.copy()
                chosen[goal_priority] = goal[goal_priority]
                chosen[backtrack] = previous[backtrack]
                # Preserve the subtle source behavior: current/back candidates
                # remain in the random draw with factor weight, even though they
                # were excluded when identifying distance-minimizing neighbors.
                distance = self.distance[human[:, None], candidates].astype(float)
                distance[~checked] = np.inf
                minimum = np.min(distance, axis=1)
                best = allowed & np.isfinite(distance) & (distance == minimum[:, None])
                number_best = best.sum(axis=1)
                base = np.divide(1 - (count-number_best)*self.factor, number_best,
                                 out=np.zeros(scenarios), where=number_best > 0)
                weights = np.where(best, base[:, None], self.factor) * allowed
                cumulative = np.cumsum(weights, axis=1)
                draw = uniforms[rows, time, human] * cumulative[:, -1]
                action = np.sum(draw[:, None] >= cumulative, axis=1)
                action = np.minimum(action, 4)
                chosen[random_move] = candidates[rows[random_move], action[random_move]]
                changed_random = random_move & (chosen != current)
                occupied[rows[changed_random], current[changed_random]] = False
                back[rows[changed_random], human[changed_random]] = current[changed_random]
                state[rows, human] = chosen
            cells[:, time+1] = state
            orders[:, time+1] = order
        return ForecastBatch(cells, orders, back, self.width, self.height)


def forecast_joint(size, obstacles, human_starts, human_goals, *, scenarios=2000,
                   steps=80, seed=None, factor=0.1) -> ForecastBatch:
    return FastJointHumanForecaster(size, obstacles, human_starts, human_goals,
                                   factor).simulate(scenarios, steps, seed=seed)
