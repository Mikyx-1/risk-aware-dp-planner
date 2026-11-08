"""Sequentially valid expected-cost certificates for independent reset worlds.

The default ``plan`` API retains the published carryover protocol. This module
deliberately uses the paper's separate reset-world protocol: each joint human
scenario starts with back=-1 and identity priority. Humans, times, vertex
events and swaps within a scenario need not be independent.
"""
from __future__ import annotations

import ctypes
import math
import random
import time

import numpy as np

from .compact import CompactCounts, load_kernel, plan_from_compact_counts, prepare_layout
from .forecasting import HumanForecaster, _coordinate, _integer
from .planning import MOVES

PROTOCOL = "independent_reset_scenarios_v1"


def _number(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'} and finite")
    return result


def _schedule(minimum, maximum):
    """A deterministic geometric schedule; the budget is also a checked look."""
    looks = [minimum]
    while looks[-1] < maximum:
        looks.append(min(2 * looks[-1], maximum))
    return looks


def transition_mask(layout):
    """A superset of all route edges, indexed by destination-state and action."""
    cells = layout.width * layout.height
    destinations = np.repeat(np.arange(cells), np.diff(layout.offsets))
    times = (layout.distance_start[destinations]
             + (np.arange(layout.n_states) - layout.offsets[destinations]) * layout.stride)
    mask = np.zeros((layout.n_states, 4), dtype=bool)
    for action, (dx, dy) in enumerate(MOVES[:4]):
        x, y = destinations % layout.width - dx, destinations // layout.width - dy
        inside = (x >= 0) & (x < layout.width) & (y >= 0) & (y < layout.height)
        sources = np.clip(y * layout.width + x, 0, cells - 1)
        ds, dg = layout.distance_start[sources], layout.distance_goal[sources]
        mask[:, action] = (inside & (sources != layout.target) & (ds >= 0) & (dg >= 0)
                           & (times > 0) & (times - 1 >= ds)
                           & (times - 1 <= layout.horizon - dg)
                           & ((times - 1 - ds) % layout.stride == 0))
    return mask


def _kl_bounds(mean, humans, n, log_alpha):
    """Chernoff-KL bands for bounded iid observations, using Bernoulli mgf domination."""
    scaled = np.ascontiguousarray(mean / humans, dtype=np.float64)
    lower, upper = np.empty_like(scaled), np.empty_like(scaled)
    library = load_kernel()
    # Guard divergence evaluation itself before inverting: an O(eps) error
    # in KL can produce a much larger endpoint error near the empirical mean.
    threshold = log_alpha / n + 64 * np.finfo(float).eps
    if library is not None:
        function = library.compact_kl_bounds
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        function.argtypes = [ctypes.c_int64, ctypes.c_double, f64, f64, f64]
        function.restype = None
        function(scaled.size, threshold, scaled, lower, upper)
    else:
        zero, one = scaled <= 0, scaled >= 1
        lower[zero], upper[zero] = 0.0, -math.expm1(-threshold)
        lower[one], upper[one] = math.exp(-threshold), 1.0
        interior = ~(zero | one)
        p = scaled[interior]
        left, right = np.zeros_like(p), p.copy()
        for _ in range(48):
            q = (left + right) / 2
            value = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
            outside = value > threshold
            left, right = np.where(outside, q, left), np.where(outside, right, q)
        lower[interior] = left
        left, right = p.copy(), np.ones_like(p)
        for _ in range(48):
            q = (left + right) / 2
            value = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
            outside = value > threshold
            left, right = np.where(outside, left, q), np.where(outside, q, right)
        upper[interior] = right
    guard = 32 * np.finfo(float).eps
    return humans * np.maximum(0.0, lower - guard), humans * np.minimum(1.0, upper + guard)


def confidence_bounds(counts, transition_sumsq, humans, *, delta, looks, mask=None,
                      _include_kl=True):
    """Simultaneous Bernstein/KL bands at each of ``looks`` fixed checks.

    Q must sum squares of *combined per-scenario transition counts*, not
    separately squared occupancy/swap components or squared batch totals.
    Maurer--Pontil (2009), Theorem 4, applied to both tails, E edges, J looks:
    Allocate half the failure budget to empirical Bernstein, half to bounded
    Chernoff-KL intervals, and intersect the two valid families. This often
    tightens zero-count transitions without discarding empirical variances.
    """
    n = _integer(counts.n_scenarios, "n_scenarios", minimum=1)
    humans = _integer(humans, "humans", minimum=1)
    looks = _integer(looks, "looks", minimum=1)
    delta = _number(delta, "delta", positive=True)
    if delta >= 1:
        raise ValueError("delta must be less than one")
    if counts.layout.allow_wait:
        raise ValueError("Adaptive certification uses four cardinal actions without waiting")
    required = transition_mask(counts.layout)
    mask = required if mask is None else np.asarray(mask, dtype=bool)
    shape = (counts.layout.n_states, 4)
    q = np.asarray(transition_sumsq)
    if mask.shape != shape or q.shape != shape:
        raise ValueError("Transition mask and second moments must match the compact layout")
    if np.any(required & ~mask):
        raise ValueError("Transition mask must include every feasible route transition")
    sums = counts.vertex[:, None].astype(float) + counts.reverse_edge
    if (not np.all(np.isfinite(q)) or np.any(q < 0)
            or np.any(sums[mask] < 0) or np.any(sums[mask] > n * humans)
            or np.any(q[mask] > humans * sums[mask])):
        raise ValueError("Invalid bounded transition moments")
    mean = sums / n
    if n == 1:
        return np.zeros(shape), np.full(shape, float(humans))
    transitions = max(1, int(mask.sum()))
    a = math.log(8 * transitions * looks / delta)
    # Float arithmetic in Q-S^2/n can lose low bits for near-constant samples.
    # Inflate, rather than deflate, the estimated variance by a roundoff bound.
    q = q.astype(float)
    residual = q - sums * mean
    roundoff = 16 * np.finfo(float).eps * np.maximum(1.0, q + sums * mean)
    if np.any(residual[mask] < -roundoff[mask]):
        raise ValueError("Second moments are inconsistent with transition sums")
    variance = np.maximum(0.0, residual + roundoff) / (n - 1)
    radius = np.sqrt(2 * variance * a / n) + 7 * humans * a / (3 * (n - 1))
    lower, upper = np.maximum(0.0, mean - radius), np.minimum(float(humans), mean + radius)
    if not _include_kl:
        return lower, upper
    kl_lower, kl_upper = _kl_bounds(mean, humans, n, math.log(4 * transitions * looks / delta))
    return np.maximum(lower, kl_lower), np.minimum(upper, kl_upper)


def _path_indices(layout, path):
    indices = []
    for t, (old, after) in enumerate(zip(path, path[1:]), 1):
        dx, dy = after[0] - old[0], after[1] - old[1]
        try:
            action = MOVES[:4].index((dx, dy))
        except ValueError as exc:
            raise ValueError("Certificate path must use cardinal moves") from exc
        node = layout.index(t, after[1] * layout.width + after[0])
        if node < 0:
            raise ValueError("Certificate path is outside the feasible layout")
        indices.append((node, action))
    return indices


def _python_weighted_plan(layout, weights):
    """Reference DP for arbitrary real transition costs, including traceback."""
    cells = layout.width * layout.height
    previous = np.full(cells, np.inf)
    previous[layout.source] = 0.0
    parents = np.full(layout.n_states, 255, dtype=np.uint8)
    best_cost, best_time = math.inf, None
    for t in range(1, layout.horizon + 1):
        current = np.full(cells, np.inf)
        for v in range(cells):
            node = layout.index(t, v)
            if node < 0:
                continue
            for action, (dx, dy) in enumerate(MOVES[:4]):
                x, y = v % layout.width - dx, v // layout.width - dy
                if not (0 <= x < layout.width and 0 <= y < layout.height):
                    continue
                u = y * layout.width + x
                if u == layout.target:
                    continue
                value = previous[u] + weights[node, action]
                if value < current[v]:
                    current[v] = value
                    parents[node] = action
        if current[layout.target] < best_cost:
            best_cost, best_time = float(current[layout.target]), t
        current[layout.target] = np.inf
        previous = current
    if best_time is None:
        raise ValueError("No route reaches the goal within the prediction horizon")
    path = [layout.target]
    for t in range(best_time, 0, -1):
        action = int(parents[layout.index(t, path[-1])])
        dx, dy = MOVES[action]
        path.append(path[-1] - dy * layout.width - dx)
    path.reverse()
    return path, best_cost


def weighted_plan(layout, weights):
    """Exact route optimization for real-valued compact transition weights."""
    layout.validate()
    if layout.allow_wait:
        raise ValueError("Adaptive certification does not support waiting")
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if weights.shape != (layout.n_states, 4) or not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite and match the compact transition shape")
    if layout.source == layout.target:
        return [(layout.source % layout.width, layout.source // layout.width)], 0.0
    library = load_kernel()
    if library is None:
        cells, cost = _python_weighted_plan(layout, weights)
    else:
        function = library.compact_weighted_plan
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        function.argtypes = [ctypes.c_int] * 6 + [i32, i32, i64, f64, i32, f64]
        function.restype = ctypes.c_int
        output = np.empty(layout.horizon + 1, dtype=np.int32)
        stats = np.empty(2, dtype=np.float64)
        status = function(layout.width, layout.height, layout.horizon,
                          layout.source, layout.target, layout.stride,
                          layout.distance_start, layout.distance_goal,
                          layout.offsets, weights, output, stats)
        if status:
            raise RuntimeError(f"Weighted compact DP failed: {status}")
        cells, cost = output[:int(stats[0]) + 1], float(stats[1])
    return [(int(v % layout.width), int(v // layout.width)) for v in cells], cost


def gap_certificate(layout, path, lower, upper, *, _diagnostics=True):
    """Bound incumbent regret using DP and cancellation of shared transitions.

    On simultaneous bands, for *every* rival q, identical directed transitions
    at identical times cancel. Thus a valid regret bound is
    sum_{e in p} U_e - min_q sum_{e in q} [U_e if e in p else L_e].
    No route enumeration or independence of route costs is needed.
    """
    shape = (layout.n_states, 4)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lower.shape != shape or upper.shape != shape
            or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper))
            or np.any(lower < 0) or np.any(lower > upper)):
        raise ValueError("Expected finite ordered nonnegative transition bands")
    layout.validate()
    path = [_coordinate(point, layout.width, layout.height, "route point") for point in path]
    if not path or tuple(path[0]) != (layout.source % layout.width, layout.source // layout.width):
        raise ValueError("Certificate route must start at the layout source")
    if tuple(path[-1]) != (layout.target % layout.width, layout.target // layout.width):
        raise ValueError("Certificate route must reach the goal")
    if len(path) - 1 > layout.horizon or any(
            tuple(p) == tuple(path[-1]) for p in path[:-1]):
        raise ValueError("Certificate route must respect deadline and terminal goal")
    if len(path) == 1:
        return {"certificate_gap": 0.0, "uncancelled_gap": 0.0,
                "challenger_path": list(path), "numerical_guard": 0.0}
    indices = _path_indices(layout, path)
    # Validate actual predecessor cells too; compact metadata is a feasible
    # superset and does not itself prove that an arbitrary supplied path is legal.
    if any(not layout.allowed[y * layout.width + x] for x, y in path):
        raise ValueError("Certificate route visits an obstacle")
    rival_weights = lower.copy()
    for node, action in indices:
        rival_weights[node, action] = upper[node, action]
    incumbent_upper = math.fsum(float(upper[node, action]) for node, action in indices)
    challenger, rival_cost = weighted_plan(layout, rival_weights)
    guard = 64 * np.finfo(float).eps * (layout.horizon + 1) * max(
        1.0, layout.horizon * float(upper.max(initial=0.0)))
    result = {"certificate_gap": max(0.0, incumbent_upper - rival_cost) + guard,
              "challenger_path": challenger, "numerical_guard": guard}
    if _diagnostics:
        _, lower_cost = weighted_plan(layout, lower)
        result["uncancelled_gap"] = max(0.0, incumbent_upper - lower_cost) + guard
    return result


def _lazy_gap_certificate(counts, transition_sumsq, humans, path, *, delta, looks,
                          mask, epsilon):
    """Refine KL bands only where the current worst challenger requires them.

    All hypothetical KL intervals still receive their confidence budget before
    sampling. Selecting which of them to evaluate is pure computation at one
    fixed statistical look; it does not introduce extra confidence checks.
    """
    layout = counts.layout
    lower, upper = confidence_bounds(counts, transition_sumsq, humans,
                                      delta=delta, looks=looks, mask=mask,
                                      _include_kl=False)
    mean = (counts.vertex[:, None].astype(float) + counts.reverse_edge) / counts.n_scenarios
    refined = np.zeros_like(mask)
    rounds = 0
    certificate = gap_certificate(layout, path, lower, upper, _diagnostics=False)
    while certificate["certificate_gap"] > epsilon and counts.n_scenarios > 1:
        needed = _path_indices(layout, path) + _path_indices(layout, certificate["challenger_path"])
        fresh = list(dict.fromkeys((node, action) for node, action in needed
                                   if not refined[node, action]))
        if not fresh:
            # This challenger's entire difference from the incumbent is now
            # fixed. Other refinements can only decrease rival regret bounds,
            # so none can improve the current worst-case gap.
            break
        nodes, actions = np.asarray(fresh, dtype=np.int64).T
        kl_lower, kl_upper = _kl_bounds(mean[nodes, actions], humans, counts.n_scenarios,
                                        math.log(4 * max(1, int(mask.sum())) * looks / delta))
        lower[nodes, actions] = np.maximum(lower[nodes, actions], kl_lower)
        upper[nodes, actions] = np.minimum(upper[nodes, actions], kl_upper)
        refined[nodes, actions] = True
        rounds += 1
        certificate = gap_certificate(layout, path, lower, upper, _diagnostics=False)
    # Diagnostic ablation uses exactly the same partially refined bands. Its
    # additional DP is included in the reported certificate/planning runtime.
    incumbent_upper = math.fsum(float(upper[node, action])
                                for node, action in _path_indices(layout, path))
    _, lower_cost = weighted_plan(layout, lower)
    certificate["uncancelled_gap"] = max(0.0, incumbent_upper - lower_cost) + certificate["numerical_guard"]
    certificate["kl_refined_transitions"] = int(refined.sum())
    certificate["refinement_rounds"] = rounds
    return certificate


def _problem(shape, obstacles, start, goal, human_starts, human_goals, horizon, factor):
    model = HumanForecaster(shape, obstacles, human_starts, human_goals, factor)
    allowed = [(cell % model.width, cell // model.width)
               for cell in range(model.grid_size) if model.legal[cell]]
    layout = prepare_layout((model.height, model.width), start, goal, allowed,
                            horizon=_integer(horizon, "horizon"), allow_wait=False)
    return model, layout


def fixed_budget_plan(*, shape, obstacles, start, goal, human_starts, human_goals,
                      scenarios=2000, horizon=80, seed=None, factor=0.1):
    """Matched count-DP baseline with independent reset scenarios, no certificate."""
    began = time.perf_counter()
    scenarios = _integer(scenarios, "scenarios", minimum=1)
    model, layout = _problem(shape, obstacles, start, goal, human_starts,
                             human_goals, horizon, factor)
    before = time.perf_counter()
    counts = model.simulate_counts(scenarios, layout.horizon, layout=layout,
                                   rng=random.Random(seed), reset_scenarios=True)
    forecast_seconds = time.perf_counter() - before
    result = plan_from_compact_counts(counts)
    result.update(forecast_scenarios=scenarios, forecasting_seconds=forecast_seconds,
                  protocol=PROTOCOL, total_seconds=time.perf_counter() - began)
    return result


def adaptive_plan(*, shape, obstacles, start, goal, human_starts, human_goals,
                  max_scenarios=2000, min_scenarios=128, epsilon=0.25,
                  delta=0.05, horizon=80, seed=None, factor=0.1,
                  refinement="full"):
    """Stop when model-expected event-count regret is at most epsilon.

    With probability >=1-delta, all returned certificate gaps cover true regret
    under the fixed independent-reset forecast model, at every scheduled look.
    Reaching the maximum does NOT imply certification: inspect ``certified``.
    This is not a collision-probability or motion-model-mismatch guarantee.
    The fixed-budget comparison must use :func:`fixed_budget_plan`, which has
    identical reset semantics and receives the identical random forecast prefix.
    """
    began = time.perf_counter()
    maximum = _integer(max_scenarios, "max_scenarios", minimum=1)
    minimum = _integer(min_scenarios, "min_scenarios", minimum=1)
    if minimum > maximum:
        raise ValueError("min_scenarios must not exceed max_scenarios")
    epsilon = _number(epsilon, "epsilon")
    delta = _number(delta, "delta", positive=True)
    if delta >= 1:
        raise ValueError("delta must be less than one")
    if refinement not in ("lazy", "full"):
        raise ValueError('refinement must be "lazy" or "full"')
    model, layout = _problem(shape, obstacles, start, goal, human_starts,
                             human_goals, horizon, factor)
    schedule = _schedule(minimum, maximum)
    mask = transition_mask(layout)
    counts = CompactCounts(np.zeros(layout.n_states, dtype=np.int64),
                           np.zeros((layout.n_states, 4), dtype=np.int64),
                           0, layout, 0.0)
    if maximum * model.humans ** 2 >= np.iinfo(np.int64).max // 4:
        raise ValueError("Cumulative second moments exceed the supported integer range")
    if maximum * model.humans * max(layout.horizon, 1) >= np.iinfo(np.int64).max // 4:
        raise ValueError("Cumulative event counts exceed the supported integer range")
    if layout.source == layout.target:
        # Terminal arrival is known before sampling and incurs no future cost.
        # A dummy normalization of one is used solely by the exact count API.
        counts.n_scenarios = 1
        result = plan_from_compact_counts(counts)
        result.update(certificate_gap=0.0, uncancelled_gap=0.0, numerical_guard=0.0,
                      challenger_path=result["path"], certified=True, stop_reason="certified",
                      forecast_scenarios=0, max_scenarios=maximum, epsilon=epsilon,
                      delta=delta, confidence_level=1 - delta, protocol=PROTOCOL,
                      guarantee_target="model_expected_collision_event_count_regret",
                      certificate_method="terminal_goal_structural_certificate",
                      checkpoint_schedule=schedule, checks=[], transition_count=int(mask.sum()),
                      refinement=refinement, kl_refined_transitions=0, refinement_rounds=0,
                      forecasting_seconds=0.0, certificate_seconds=0.0, selection_seconds=0.0,
                      total_seconds=time.perf_counter() - began)
        return result
    q = np.zeros((layout.n_states, 4), dtype=np.int64)
    stream = model.stream_counts(layout=layout, rng=random.Random(seed),
                                  reset_scenarios=True, moments=True)
    history = []
    forecast_seconds = certificate_seconds = selection_seconds = 0.0
    for n in schedule:
        before = time.perf_counter()
        batch = stream.draw(n - counts.n_scenarios)
        forecast_seconds += time.perf_counter() - before
        counts.vertex += batch.vertex
        counts.reverse_edge += batch.reverse_edge
        counts.n_scenarios = n
        counts.build_seconds += batch.build_seconds
        q += batch.transition_sumsq
        before = time.perf_counter()
        result = plan_from_compact_counts(counts)
        selection_seconds += time.perf_counter() - before
        before = time.perf_counter()
        if refinement == "lazy":
            certificate = _lazy_gap_certificate(counts, q, model.humans, result["path"],
                                                 delta=delta, looks=len(schedule), mask=mask,
                                                 epsilon=epsilon)
        else:
            lower, upper = confidence_bounds(counts, q, model.humans, delta=delta,
                                              looks=len(schedule), mask=mask)
            certificate = gap_certificate(layout, result["path"], lower, upper)
            certificate.update(kl_refined_transitions=int(mask.sum()), refinement_rounds=1)
        certificate_seconds += time.perf_counter() - before
        certified = certificate["certificate_gap"] <= epsilon
        history.append({"scenarios": n, "empirical_cost": result["forecast_expected_conflicts"],
                        "certificate_gap": certificate["certificate_gap"],
                        "uncancelled_gap": certificate["uncancelled_gap"],
                        "kl_refined_transitions": certificate["kl_refined_transitions"],
                        "refinement_rounds": certificate["refinement_rounds"],
                        "certified": certified})
        if certified:
            break
    result.update(certificate)
    result.update(certified=certified,
                  stop_reason="certified" if certified else "budget_exhausted",
                  forecast_scenarios=counts.n_scenarios,
                  max_scenarios=maximum, epsilon=epsilon, delta=delta,
                  confidence_level=1 - delta, protocol=PROTOCOL,
                  refinement=refinement,
                  guarantee_target="model_expected_collision_event_count_regret",
                  certificate_method="bernstein_kl_shared_transition_dp",
                  checkpoint_schedule=schedule, checks=history,
                  transition_count=int(mask.sum()), forecasting_seconds=forecast_seconds,
                  certificate_seconds=certificate_seconds, selection_seconds=selection_seconds,
                  total_seconds=time.perf_counter() - began)
    return result
