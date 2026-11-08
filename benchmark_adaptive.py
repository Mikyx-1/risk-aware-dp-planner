#!/usr/bin/env python3
"""Paired adaptive/fixed-budget DP study in independent reset worlds.

Geometry is selected before planner outcomes using the paper's existing
``revision_study.scene`` generator. All methods receive the identical seeded
forecast prefix. Timing includes model construction, layout, forecast/counting,
DP, and certificate checks, and excludes imports/native compilation. Held-out
worlds, raw-trajectory audits, and serialization run outside planning timers.

Example:
    python benchmark_adaptive.py --families rooms,blocks --sizes 8,12 \
        --densities .02,.06 --slacks 2 --seeds 0,1 --epsilons .25,.5 \
        --max-scenarios 4096 --output comparison_runs/adaptive_benchmark.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _digest(*values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(value if isinstance(value, bytes)
                      else json.dumps(value, sort_keys=True, default=_json_default).encode())
    return digest.hexdigest()


def _seed(*values):
    return int(_digest(values)[:16], 16)


def make_case(family, size, density, slack, scene_seed, max_scenarios, executions):
    """Reuse existing reset-world maps without outcome-based scene rejection."""
    from comparison_workflow.revision_study import scene

    inputs, shortest = scene(family, size, density,
                             _seed("adaptive_scene", family, size, density, scene_seed))
    inputs["obstacles"] = sorted(inputs["obstacles"])
    case = dict(
        id=f"{family}_{size}_density{density}_slack{slack}_seed{scene_seed}",
        family=family, size=size, density=density, slack=slack,
        scene_seed=scene_seed, shortest_distance=shortest,
        **inputs, factor=.1, horizon=shortest + slack,
        max_scenarios=max_scenarios, executions=executions,
        forecast_seed=_seed("adaptive_prediction", family, size, density, scene_seed),
        execution_seed=_seed("adaptive_execution", family, size, density, scene_seed),
    )
    case["input_sha256"] = _digest(case)
    return case


def encoded_events(path, cells, width):
    """Per-scenario stable-human event count; time zero and post-goal excluded."""
    robot = np.asarray([y * width + x for x, y in path])
    human = cells[:, :len(robot), :]
    vertex = human[:, 1:, :] == robot[None, 1:, None]
    swap = ((human[:, 1:, :] == robot[None, :-1, None]) &
            (human[:, :-1, :] == robot[None, 1:, None]))
    return np.count_nonzero(vertex | swap, axis=(1, 2))


def _planner_inputs(case):
    return {key: case[key] for key in (
        "shape", "obstacles", "start", "goal", "human_starts", "human_goals",
        "horizon", "factor")}


def _prewarm():
    from risk_aware_dp import HumanForecaster, prepare_layout
    from risk_aware_dp.compact import load_kernel

    load_kernel()
    layout = prepare_layout((1, 2), (0, 0), (1, 0), horizon=1)
    model = HumanForecaster((1, 2), [], [(1, 0)], [(1, 0)])
    model.simulate_counts(2, 1, layout=layout, rng=random.Random(0),
                          reset_scenarios=True, moments=True)


def evaluate_case(case, epsilon, *, delta=.05, min_scenarios=128, repeats=3,
                  refinement="full"):
    """Run paired timed calls, then independent audits and held-out evaluation."""
    from risk_aware_dp import (HumanForecaster, counts_from_encoded,
                               plan_from_compact_counts, prepare_layout)
    from risk_aware_dp.adaptive import adaptive_plan, fixed_budget_plan

    common = _planner_inputs(case)
    methods = {
        "adaptive": lambda: adaptive_plan(
            **common, seed=case["forecast_seed"],
            max_scenarios=case["max_scenarios"], min_scenarios=min_scenarios,
            epsilon=epsilon, delta=delta, refinement=refinement),
        "fixed": lambda: fixed_budget_plan(
            **common, seed=case["forecast_seed"], scenarios=case["max_scenarios"]),
    }
    retained, times, details = {}, {name: [] for name in methods}, []
    # Alternate the first method across repetitions and predetermined cases.
    initial_order = int(case["input_sha256"][-1], 16) % 2
    for repeat in range(repeats):
        order = ("adaptive", "fixed") if (repeat + initial_order) % 2 == 0 else ("fixed", "adaptive")
        for name in order:
            before = time.perf_counter()
            result = methods[name]()
            elapsed = time.perf_counter() - before
            if name in retained:
                for key in ("path", "forecast_scenarios", "forecast_expected_conflicts"):
                    if result[key] != retained[name][key]:
                        raise AssertionError(f"Repeated {name} call changed {key}")
            retained[name] = result
            times[name].append(elapsed)
            details.append(dict(method=name, repeat=repeat, order=list(order),
                                wall_seconds=elapsed,
                                reported_total_seconds=result["total_seconds"]))

    model = HumanForecaster(case["shape"], case["obstacles"],
                           case["human_starts"], case["human_goals"], case["factor"])
    full = model.simulate(case["max_scenarios"], case["horizon"],
                          rng=random.Random(case["forecast_seed"]),
                          reset_scenarios=True).cells
    consumed = retained["adaptive"]["forecast_scenarios"]
    if not 0 <= consumed <= case["max_scenarios"]:
        raise AssertionError("Adaptive planner exceeded the common forecast cap")
    # Independently reconstruct exactly the prefix consumed by adaptive DP.
    # These audits occur after timing, never in the adaptive planning pipeline.
    prefix = model.simulate(max(consumed, 1), case["horizon"],
                            rng=random.Random(case["forecast_seed"]),
                            reset_scenarios=True).cells[:consumed]
    if not np.array_equal(full[:consumed], prefix):
        raise AssertionError("Reset forecasts changed when split at stopping time")
    blocked = {tuple(p) for p in case["obstacles"]}
    allowed = [(x, y) for y in range(case["shape"][0])
               for x in range(case["shape"][1])
               if (x, y) not in blocked]
    layout = prepare_layout(case["shape"], case["start"], case["goal"], allowed,
                            horizon=case["horizon"])
    prefix_optimum = plan_from_compact_counts(counts_from_encoded(prefix, layout))
    if prefix_optimum["path"] != retained["adaptive"]["path"]:
        raise AssertionError("Adaptive route differs from exact DP on its raw forecast prefix")
    future = model.simulate(case["executions"], case["horizon"],
                            rng=random.Random(case["execution_seed"]),
                            reset_scenarios=True).cells

    result = dict(case=case, epsilon=epsilon, delta=delta, refinement=refinement,
                  min_scenarios=min_scenarios, repeats=repeats,
                  forecast_sha256=_digest(full.tobytes()),
                  prefix_sha256=_digest(prefix.tobytes()),
                  execution_sha256=_digest(future.tobytes()),
                  prefix_verified=True, prefix_optimum_verified=True, timing_runs=details)
    width = case["shape"][1]
    for name, planned in retained.items():
        n = planned["forecast_scenarios"]
        forecast_events = encoded_events(planned["path"], full[:n], width)
        if n:
            expected = float(np.mean(forecast_events))
            if not math.isclose(expected, planned["forecast_expected_conflicts"],
                                rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError(f"{name} counts disagree with raw stable-ID scoring")
        heldout = encoded_events(planned["path"], future, width)
        saved = {key: planned[key] for key in (
            "path", "steps", "forecast_expected_conflicts", "forecast_scenarios",
            "certified", "certificate_gap", "stop_reason", "certificate_seconds",
            "total_seconds", "dp_seconds", "selection_seconds", "forecasting_seconds", "checks",
            "uncancelled_gap", "checkpoint_schedule", "transition_count",
            "certificate_method", "protocol", "kl_refined_transitions",
            "refinement_rounds", "refinement") if key in planned}
        saved.update(
            wall_seconds_median=statistics.median(times[name]),
            wall_seconds_samples=times[name],
            full_budget_empirical_events=float(np.mean(encoded_events(planned["path"], full, width))),
            heldout_mean_events=float(np.mean(heldout)),
            heldout_success_rate=float(np.mean(heldout == 0)),
        )
        result[name] = saved

    adaptive, fixed = result["adaptive"], result["fixed"]
    result.update(
        forecast_fraction=consumed / case["max_scenarios"],
        time_ratio=adaptive["wall_seconds_median"] / fixed["wall_seconds_median"],
        saved_wall_seconds=fixed["wall_seconds_median"] - adaptive["wall_seconds_median"],
        heldout_event_difference=adaptive["heldout_mean_events"] - fixed["heldout_mean_events"],
        heldout_success_difference=adaptive["heldout_success_rate"] - fixed["heldout_success_rate"],
        full_budget_empirical_difference=adaptive["full_budget_empirical_events"] - fixed["full_budget_empirical_events"],
        cancellation_decisive=bool(adaptive["certified"] and
                                   adaptive.get("uncancelled_gap", 0.) > epsilon),
    )
    if result["full_budget_empirical_difference"] < -1e-12:
        raise AssertionError("Adaptive route scored below exact full-budget DP optimum")
    return result


def summarize(rows):
    """Retain all cases, including exhausted budgets and negative time savings."""
    if not rows:
        return dict(cases=0)
    count = len(rows)
    by_epsilon = {}
    for epsilon in sorted({row["epsilon"] for row in rows}):
        subset = [row for row in rows if row["epsilon"] == epsilon]
        by_epsilon[str(epsilon)] = summarize(subset) if len(subset) < count else None
    output = dict(
        cases=count,
        certified_cases=sum(bool(row["adaptive"]["certified"]) for row in rows),
        early_stops=sum(row["forecast_fraction"] < 1 for row in rows),
        faster_cases=sum(row["saved_wall_seconds"] > 0 for row in rows),
        cancellation_decisive_cases=sum(row.get("cancellation_decisive", False) for row in rows),
        mean_forecast_fraction=statistics.mean(row["forecast_fraction"] for row in rows),
        mean_time_ratio=statistics.mean(row["time_ratio"] for row in rows),
        median_time_ratio=statistics.median(row["time_ratio"] for row in rows),
        ratio_of_total_median_times=(sum(row["adaptive"]["wall_seconds_median"] for row in rows)
                                    / sum(row["fixed"]["wall_seconds_median"] for row in rows)),
        mean_heldout_event_difference=statistics.mean(row["heldout_event_difference"] for row in rows),
        mean_heldout_success_difference=statistics.mean(row["heldout_success_difference"] for row in rows),
        max_full_budget_empirical_difference=max(row["full_budget_empirical_difference"] for row in rows),
    )
    if len(by_epsilon) > 1:
        output["by_epsilon"] = by_epsilon
    return output


def _source_hashes():
    paths = [Path(__file__), ROOT / "comparison_workflow/revision_study.py"]
    paths.extend(sorted(path for path in (ROOT / "src/risk_aware_dp").rglob("*")
                        if path.suffix in (".py", ".cpp", ".hpp")))
    return {str(path.relative_to(ROOT)): _digest(path.read_bytes())
            for path in paths if path.exists()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", default="rooms,blocks")
    parser.add_argument("--sizes", default="8,12")
    parser.add_argument("--densities", default=".02,.06")
    parser.add_argument("--slacks", default="2")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--epsilons", default=".25,.5")
    parser.add_argument("--max-scenarios", type=int, default=4096)
    parser.add_argument("--min-scenarios", type=int, default=128)
    parser.add_argument("--executions", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--delta", type=float, default=.05)
    parser.add_argument("--refinement", choices=("lazy", "full"), default="full")
    parser.add_argument("--output", type=Path, default=ROOT / "comparison_runs/adaptive_benchmark.json")
    args = parser.parse_args(argv)
    if (args.max_scenarios < 2 or args.min_scenarios < 2 or
            args.min_scenarios > args.max_scenarios or args.executions < 1 or
            args.repeats < 1 or not 0 < args.delta < 1):
        parser.error("require 2 <= min <= max, positive executions/repeats, and 0 < delta < 1")
    try:
        families = args.families.split(",")
        sizes = [int(value) for value in args.sizes.split(",")]
        densities = [float(value) for value in args.densities.split(",")]
        slacks = [int(value) for value in args.slacks.split(",")]
        seeds = [int(value) for value in args.seeds.split(",")]
        epsilons = [float(value) for value in args.epsilons.split(",")]
        if (set(families) - {"rooms", "slalom", "blocks"} or min(sizes) < 4 or
                any(not math.isfinite(d) or d <= 0 or d >= 1 for d in densities) or min(slacks) < 0 or
                any(not math.isfinite(e) or e < 0 for e in epsilons)):
            raise ValueError
    except ValueError:
        parser.error("invalid family, size, density, slack, seed, or epsilon list")
    cases = [make_case(*values, args.max_scenarios, args.executions)
             for values in itertools.product(families, sizes, densities, slacks, seeds)]
    _prewarm()
    rows = []
    manifest = dict(
        protocol="adaptive_iid_reset_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version, numpy=np.__version__, platform=platform.platform(),
        design=dict(families=families, sizes=sizes, densities=densities, slacks=slacks,
                    seeds=seeds, epsilons=epsilons, max_scenarios=args.max_scenarios,
                    min_scenarios=args.min_scenarios, executions=args.executions,
                    repeats=args.repeats, delta=args.delta, refinement=args.refinement),
        forecast_protocol="Every scenario starts with back=-1 and order=identity; human states/innovations within a scenario may be dependent. Methods use identical seeded prefixes and maximum budgets.",
        timing="Sequential same-process calls after prewarming native libraries; alternating method order. External wall timer covers full API call including certificate overhead. Raw-prefix audit and held-out evaluation run afterward.",
        interpretation="Held-out differences are descriptive paired measurements, not proof of certificate coverage or of collision-probability optimality. Population guarantees concern the matched forecast model only. No outcome-based scene rejection.",
        refinement=args.refinement, sources_sha256=_source_hashes(), rows=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for epsilon in epsilons:
            row = evaluate_case(case, epsilon, delta=args.delta,
                                min_scenarios=args.min_scenarios, repeats=args.repeats,
                                refinement=args.refinement)
            rows.append(row)
            manifest["summary"] = summarize(rows)
            args.output.write_text(json.dumps(manifest, indent=2, default=_json_default) + "\n")
            print(json.dumps(dict(case=case["id"], epsilon=epsilon,
                                  forecasts=row["adaptive"]["forecast_scenarios"],
                                  certified=row["adaptive"]["certified"],
                                  time_ratio=row["time_ratio"]), default=_json_default), flush=True)
    manifest["sources_sha256_at_finish"] = _source_hashes()
    manifest["sources_unchanged_during_run"] = (
        manifest["sources_sha256"] == manifest["sources_sha256_at_finish"])
    args.output.write_text(json.dumps(manifest, indent=2, default=_json_default) + "\n")
    print(json.dumps(manifest["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
