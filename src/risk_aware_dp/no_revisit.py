"""Exact elementary-route comparison using a deadline-bounded suffix history.

This adapts established bounded-cycle / last-k-vertex dynamic programming to
the planner's deadline and forecast event costs; it does not claim a new
general elementary-path algorithm. Waiting and replanning are not allowed.

Let D be obstacle-aware shortest-path distance and H = D + S the deadline.
If a deadline-feasible walk repeats a vertex after l moves, deleting that
closed segment leaves a start-goal walk, so D <= H - l and l <= S. On a
four-neighbor grid l is even. Thus retaining the last B = 2 floor(S / 2)
vertices (including the current vertex) before each move detects every
possible revisit. For B = 0 only the current location is needed. Distance
pruning discards prefixes that cannot finish by H, so an undetected longer
repeat cannot become a returned route.

States are (time, suffix). Among prefixes with the same state we keep the
least integer event count, then the least reversed action sequence. Future
costs and legal extensions depend only on that state. This proves the usual
DP dominance rule and reproduces the unrestricted planner's action ties
whenever its selected route is elementary. Goal arrival is terminal, and
equal-cost goal arrivals prefer the earliest time.

There are at most |V| * 4**max(B-1, 0) suffix states per layer and
O(H |V| 4**B) labels/extensions on this bounded-degree grid. Each extension
uses O(max(B,1)) tuple work and arithmetic on O(H)-bit Python tie ranks;
the latter adds O(H) worst-case bit work, rather than constant word work.
Rolling dictionaries retain two suffix layers; traceback retains one packed
parent/cell record per created label. The method is exponential in slack,
not a uniformly scalable replacement for ordinary DP.
"""
from __future__ import annotations

from array import array
import time

import numpy as np

from .compact import CompactCounts, _coordinate, _integer, prepare_layout
from .planning import ForecastCounts, MOVES, forecast_counts


def _prepare_dense(counts, start, goal, allowed_states, horizon):
    width = _integer(counts.width, 'width', 1)
    height = _integer(counts.height, 'height', 1)
    cells = width * height
    vertex, reverse = counts.vertex, counts.reverse_edge
    if (not isinstance(vertex, np.ndarray) or vertex.ndim != 2 or
            vertex.shape[0] < 1 or vertex.shape[1] != cells or
            not np.issubdtype(vertex.dtype, np.integer) or
            not isinstance(reverse, np.ndarray) or
            reverse.shape != (vertex.shape[0], cells, 4) or
            not np.issubdtype(reverse.dtype, np.integer)):
        raise ValueError('Dense counts require integer time-cell event arrays')
    if np.any(vertex < 0) or np.any(reverse < 0):
        raise ValueError('Forecast event counts must be nonnegative')
    horizon = vertex.shape[0] - 1 if horizon is None else _integer(horizon, 'horizon')
    if horizon >= vertex.shape[0]:
        raise ValueError('Requested horizon exceeds the forecasts')
    if start is None or goal is None:
        raise ValueError('Dense counts require start and goal')
    return prepare_layout((height, width), start, goal, allowed_states,
                          horizon=horizon, allow_wait=False)


def _prepare_compact(counts, start, goal, allowed_states, horizon):
    layout = counts.layout.validate()
    if layout.allow_wait:
        raise ValueError('The no-revisit comparator does not allow waiting')
    if (not isinstance(counts.vertex, np.ndarray) or
            counts.vertex.shape != (layout.n_states,) or
            not np.issubdtype(counts.vertex.dtype, np.integer) or
            not isinstance(counts.reverse_edge, np.ndarray) or
            counts.reverse_edge.shape != (layout.n_states, 4) or
            not np.issubdtype(counts.reverse_edge.dtype, np.integer)):
        raise ValueError('Compact counts require integer arrays matching their layout')
    if np.any(counts.vertex < 0) or np.any(counts.reverse_edge < 0):
        raise ValueError('Forecast event counts must be nonnegative')
    for point, expected, name in ((start, layout.source, 'start'),
                                  (goal, layout.target, 'goal')):
        if point is not None and _coordinate(point, layout.width, layout.height, name) != expected:
            raise ValueError(f'Compact counts fix the {name}')
    if horizon is not None and _integer(horizon, 'horizon') != layout.horizon:
        raise ValueError('Compact counts fix the horizon')
    if allowed_states is not None:
        allowed = np.zeros_like(layout.allowed)
        for point in allowed_states:
            allowed[_coordinate(point, layout.width, layout.height, 'allowed state')] = 1
        if not np.array_equal(allowed, layout.allowed):
            raise ValueError('Compact counts fix the allowed states')
    if (layout.distance_start[layout.target] < 0 or
            layout.distance_start[layout.target] > layout.horizon):
        raise ValueError('No route reaches the goal within the prediction horizon')
    return layout


def no_revisit_plan_from_counts(counts, start=None, goal=None,
                               allowed_states=None, horizon=None, *,
                               allow_wait=False):
    """Minimize the existing event objective over all spatially simple routes.

    ``counts`` may be dense ``ForecastCounts`` or ``CompactCounts``. Dense
    counts require endpoints. A compact layout already fixes the endpoints,
    traversable cells, and deadline; supplied overrides must match it exactly.
    Neither form regenerates forecasts or changes the scoring rule.

    The returned fields match the ordinary planner, with suffix-state counts
    and ``history_vertices`` B added. B excludes the location-only state used
    when S < 2. ``states_created`` includes the initial label and, if present,
    one terminal label. ``traceback_bytes`` counts packed parent/cell arrays,
    not Python dictionaries; measure process peak memory for total resources.
    """
    before = time.perf_counter()
    if allow_wait:
        raise ValueError('The no-revisit comparator does not allow waiting')
    if isinstance(counts, ForecastCounts):
        layout = _prepare_dense(counts, start, goal, allowed_states, horizon)
        compact = False
    elif isinstance(counts, CompactCounts):
        layout = _prepare_compact(counts, start, goal, allowed_states, horizon)
        compact = True
    else:
        raise ValueError('Expected ForecastCounts or CompactCounts')
    n_scenarios = _integer(counts.n_scenarios, 'n_scenarios', 1)
    source, target = layout.source, layout.target
    width, height, deadline = layout.width, layout.height, layout.horizon
    shortest = int(layout.distance_start[target])
    slack = deadline - shortest
    history = 2 * (slack // 2)
    window = max(history, 1)

    # Each dictionary value is (integer cost, reversed-action rank, node id).
    # Only two dictionaries are live; older suffix tuples are not retained.
    parents, cells = array('q', [-1]), array('i', [source])
    previous = {(source,): (0, 0, 0)}
    best = (0, 0, 0) if source == target else None
    best_node = 0 if source == target else None
    peak_layer, peak_active, transitions = 1, 1, 0
    neighbors = {}
    if source != target:
        for cell in np.flatnonzero(layout.allowed):
            cell = int(cell)
            x, y = cell % width, cell // width
            legal = []
            for action, (dx, dy) in enumerate(MOVES[:4]):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    destination = ny * width + nx
                    if layout.allowed[destination]:
                        legal.append((action, destination))
            neighbors[cell] = legal

    power = 1
    for t in range(1, deadline + 1 if source != target else 1):
        current = {}
        for suffix, (cost, rank, parent_node) in previous.items():
            cell = suffix[-1]
            for action, destination in neighbors[cell]:
                transitions += 1
                distance = int(layout.distance_goal[destination])
                if distance < 0 or t + distance > deadline or destination in suffix:
                    continue
                if compact:
                    node = layout.index(t, destination)
                    if node < 0:
                        raise ValueError('Compact layout excludes a reachable transition')
                    step = int(counts.vertex[node]) + int(counts.reverse_edge[node, action])
                else:
                    step = int(counts.vertex[t, destination]) + int(counts.reverse_edge[t, cell, action])
                value, tie = cost + step, rank + action * power
                if destination == target:
                    candidate = (value, t, tie)
                    if best is None or candidate < best:
                        best = candidate
                        if best_node is None:
                            best_node = len(parents)
                            parents.append(parent_node)
                            cells.append(target)
                        else:
                            parents[best_node] = parent_node
                    continue
                next_suffix = (suffix + (destination,))[-window:]
                existing = current.get(next_suffix)
                if existing is None:
                    node = len(parents)
                    parents.append(parent_node)
                    cells.append(destination)
                    current[next_suffix] = (value, tie, node)
                elif (value, tie) < existing[:2]:
                    node = existing[2]
                    parents[node] = parent_node
                    current[next_suffix] = (value, tie, node)
        peak_layer = max(peak_layer, len(current))
        peak_active = max(peak_active, len(previous) + len(current))
        previous = current
        power *= 4
        if not previous:
            break
    if best is None:
        # A shortest path is simple, so a valid prepared layout always has one.
        raise ValueError('No route reaches the goal within the prediction horizon')
    value, steps, _ = best
    path = []
    node = best_node
    while node >= 0:
        cell = cells[node]
        path.append((cell % width, cell // width))
        node = parents[node]
    path.reverse()
    if (len(path) != steps + 1 or len(set(path)) != len(path) or
            path[0] != (source % width, source // width)):
        raise AssertionError('Broken no-revisit traceback')
    return {
        'path': path, 'steps': steps,
        'forecast_total_conflicts': value,
        'forecast_expected_conflicts': value / n_scenarios,
        'allow_wait': False, 'allow_revisit': False,
        'histogram_seconds': counts.build_seconds,
        'dp_seconds': time.perf_counter() - before,
        'shortest_distance': shortest, 'slack': slack,
        'effective_slack': history, 'history_vertices': history,
        'states_created': len(parents), 'peak_layer_states': peak_layer,
        'peak_active_states': peak_active,
        'transitions_considered': transitions,
        'traceback_bytes': (parents.itemsize + cells.itemsize) * len(parents),
    }


def no_revisit_plan_from_compact_counts(counts):
    """Convenience entry point for the same compact counts as ordinary DP."""
    if not isinstance(counts, CompactCounts):
        raise ValueError('Expected CompactCounts')
    return no_revisit_plan_from_counts(counts)


def no_revisit_plan(scenarios, start, goal, shape, allowed_states=None,
                    horizon=None, *, allow_wait=False):
    """Plan an exact spatially simple route from supplied joint forecasts."""
    if allow_wait:
        raise ValueError('The no-revisit comparator does not allow waiting')
    counts = forecast_counts(scenarios, shape)
    return no_revisit_plan_from_counts(counts, start, goal, allowed_states,
                                       horizon=horizon)
