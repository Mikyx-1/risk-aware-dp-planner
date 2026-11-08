#!/usr/bin/env python3
"""Paired experiments for the deadline-slack no-revisit comparator.

Every algorithm/case runs in a fresh process, regenerating and hashing the same
compact forecast counts and held-out execution batch. Forecasts within a batch
retain the source model's carryover dependence; uncertainty is summarized by
resampling independently seeded scenes, never by treating trajectories as iid.

Example (primary experiment):
    python benchmark_revisits.py --sizes 6,10 --slacks 0,2,4,6 \
        --humans 2,6 --seeds 0,1,2,3,4,5,6,7,8,9 \
        --output docs/revisit_benchmark.json

Resource comparison with a conventional full-visited-set exact DP:
    python benchmark_revisits.py --sizes 6,8 --slacks 0,2 --humans 2 \
        --families open --seeds 0,1,2 --full-reference --timeout 60 \
        --output docs/revisit_full_reference.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _integers(value):
    try:
        result = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result or any(part < 0 for part in result):
        raise argparse.ArgumentTypeError("expected nonnegative integers")
    return result


def _digest(*values):
    result = hashlib.sha256()
    for value in values:
        result.update(value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode())
    return result.hexdigest()


def _seed(tag, *values):
    return int(_digest(tag, values)[:16], 16)


def _peak_rss():
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def make_case(size, humans, seed, slack, family, scenarios, executions):
    """Fixed map, nested human layouts, independent prediction/execution seeds."""
    if size < 3:
        raise ValueError("stochastic map sizes must be at least 3")
    obstacles = set()
    if family == "chokepoint":
        obstacles = {(size // 2, y) for y in range(size) if y != size // 2}
    elif family == "pockets":
        allowed = {(x, size // 2) for x in range(size)}
        allowed |= {(x, size // 2 - 1) for x in range(0, size, 2)}
        obstacles = {(x, y) for y in range(size) for x in range(size)} - allowed
    elif family != "open":
        raise ValueError(f"unknown map family: {family}")
    if family == "pockets":
        start, goal = (0, size // 2), (size - 1, size // 2)
    else:
        start, goal = (0, 0), (size - 1, size - 1)
    legal = [(x, y) for y in range(size) for x in range(size) if (x, y) not in obstacles]
    # Opposing human traffic; shuffle full lists so K=2 is nested inside K=6.
    starts = [point for point in legal if point[0] >= size // 2]
    goals = [point for point in legal if point[0] < size // 2]
    rng = random.Random(_seed("layout", family, size, seed))
    rng.shuffle(starts)
    rng.shuffle(goals)
    if humans > min(len(starts), len(goals)):
        # Pocket maps can have fewer than K cells in one half. Keep unique
        # initial positions by using all legal cells, with explicit provenance.
        starts, goals = legal.copy(), legal.copy()
        rng.shuffle(starts)
        rng.shuffle(goals)
    if humans > len(legal):
        raise ValueError("humans exceed traversable cells")
    from risk_aware_dp import prepare_layout
    provisional = prepare_layout((size, size), start, goal, legal, horizon=size * size)
    shortest = int(provisional.distance_start[provisional.target])
    case = {
        "id": f"{family}_{size}x{size}_k{humans}_seed{seed}_slack{slack}",
        "family": family, "size": size, "humans": humans, "scene_seed": seed,
        "shape": [size, size], "obstacles": sorted(obstacles),
        "start": start, "goal": goal, "human_starts": starts[:humans],
        "human_goals": goals[:humans], "factor": 0.1,
        "shortest_distance": shortest, "slack": slack, "horizon": shortest + slack,
        "scenarios": scenarios, "executions": executions,
        "forecast_seed": _seed("prediction", family, size, humans, seed),
        "execution_seed": _seed("execution", family, size, humans, seed),
        "traversable_cells": len(legal), "human_density": humans / len(legal),
    }
    case["input_sha256"] = _digest(case)
    return case


def witness_case(scenarios, executions):
    """A hand-constructed transient hazard; separate from stochastic evidence.

    The straight corridor is the only simple start-goal path. A two-step trip
    into the starting alcove delays the robot until a human exits at the goal
    alcove. Human transitions are legal cardinal moves or waits.
    """
    allowed = {(x, 0) for x in range(4)} | {(0, 1), (3, 1)}
    return {
        "id": "constructed_transient_hazard", "family": "constructed",
        "size": 4, "humans": 1, "scene_seed": 0,
        "shape": [2, 4], "obstacles": sorted({(x, y) for y in range(2) for x in range(4)} - allowed),
        "start": [0, 0], "goal": [3, 0], "shortest_distance": 3,
        "slack": 2, "horizon": 5, "scenarios": scenarios,
        "executions": executions, "traversable_cells": len(allowed),
        "human_density": 1 / len(allowed),
        "human_path": [[1, 0], [1, 0], [2, 0], [3, 0], [3, 1], [3, 1]],
        "sampling": "identical deterministic handcrafted trajectory in every prediction and execution; illustrative, no population inference",
    }


def full_visited_plan(counts):
    """Conventional exact elementary-path DP with the entire visited set.

    Key (cell, frozenset(visited)); histories merge only when visited sets are
    identical. Full reverse-action rank matches dense DP's deterministic tie
    convention. This intentionally unoptimized Python reference is a resource
    baseline, never evidence of an algorithmic speedup from language changes.
    """
    from risk_aware_dp.planning import MOVES
    layout = counts.layout
    nodes = [(-1, layout.source)]
    # value = integer event count, reverse-action rank, traceback node
    previous = {(layout.source, frozenset([layout.source])): (0, 0, 0)}
    best = None
    created, peak_layer, considered = 1, 1, 0
    before = time.perf_counter()
    for t in range(1, layout.horizon + 1):
        pending = {}
        for (cell, visited), (cost, rank, parent) in previous.items():
            x, y = cell % layout.width, cell // layout.width
            for action, (dx, dy) in enumerate(MOVES[:4]):
                considered += 1
                nx, ny = x + dx, y + dy
                if not (0 <= nx < layout.width and 0 <= ny < layout.height):
                    continue
                destination = ny * layout.width + nx
                state = layout.index(t, destination)
                if state < 0 or destination in visited:
                    continue
                value = cost + int(counts.vertex[state]) + int(counts.reverse_edge[state, action])
                new_rank = rank + (action << (2 * (t - 1)))
                key = (destination, visited | {destination})
                old = pending.get(key)
                if old is None or (value, new_rank) < old[:2]:
                    pending[key] = (value, new_rank, parent)
        current = {}
        for key, (cost, rank, parent) in pending.items():
            destination, _ = key
            node = len(nodes)
            nodes.append((parent, destination))
            created += 1
            if destination == layout.target:
                candidate = (cost, t, rank, node)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
            else:
                current[key] = cost, rank, node
        peak_layer = max(peak_layer, len(pending))
        previous = current
    if layout.source == layout.target:
        best = (0, 0, 0, 0)
    if best is None:
        raise ValueError("No simple route reaches the goal within the horizon")
    cost, steps, _, node = best
    path = []
    while node >= 0:
        parent, cell = nodes[node]
        path.append((cell % layout.width, cell // layout.width))
        node = parent
    path.reverse()
    return {
        "path": path, "steps": steps, "forecast_total_conflicts": cost,
        "forecast_expected_conflicts": cost / counts.n_scenarios,
        "dp_seconds": time.perf_counter() - before, "states_created": created,
        "peak_layer_states": peak_layer, "transitions_considered": considered,
    }


def _encoded_events(path, cells, width):
    """Independent identity-preserving evaluator; excludes t=0, terminal goal."""
    import numpy as np
    robot = np.asarray([y * width + x for x, y in path])
    human = cells[:, :len(path), :]
    vertex = human[:, 1:, :] == robot[None, 1:, None]
    swap = ((human[:, 1:, :] == robot[None, :-1, None]) &
            (human[:, :-1, :] == robot[None, 1:, None]))
    return np.count_nonzero(vertex | swap, axis=(1, 2))


def _worker():
    import numpy as np
    from risk_aware_dp import HumanForecaster, counts_from_encoded, prepare_layout, plan_from_compact_counts
    from risk_aware_dp.no_revisit import no_revisit_plan_from_counts

    request = json.load(sys.stdin)
    case, method = request["case"], request["method"]
    baseline_rss = _peak_rss()
    before = time.perf_counter()
    height, width = case["shape"]
    obstacles = {tuple(point) for point in case["obstacles"]}
    allowed = [(x, y) for y in range(height) for x in range(width) if (x, y) not in obstacles]
    layout = prepare_layout(case["shape"], case["start"], case["goal"], allowed, case["horizon"])
    if case["family"] == "constructed":
        human_path = np.asarray(case["human_path"], dtype=np.int32)
        encoded = human_path[:, 1] * width + human_path[:, 0]
        prediction = np.broadcast_to(encoded[None, :, None], (case["scenarios"], len(encoded), 1)).copy()
        counts = counts_from_encoded(prediction, layout)
        model = None
    else:
        model = HumanForecaster(case["shape"], case["obstacles"], case["human_starts"], case["human_goals"], case["factor"])
        counts = model.simulate_counts(case["scenarios"], case["horizon"], layout=layout, rng=random.Random(case["forecast_seed"]))
    preprocessing_seconds = time.perf_counter() - before
    planner = {"revisits": plan_from_compact_counts, "no_revisit": no_revisit_plan_from_counts,
               "full_visited": full_visited_plan}[method]
    planning_before = time.perf_counter()
    result = planner(counts)
    planning_seconds = time.perf_counter() - planning_before
    total_seconds = time.perf_counter() - before
    peak_rss = _peak_rss()  # capture BEFORE generating held-out trajectories
    count_hash = _digest(counts.vertex.tobytes(), counts.reverse_edge.tobytes(), counts.n_scenarios)
    if case["family"] == "constructed":
        future = np.broadcast_to(encoded[None, :, None], (case["executions"], len(encoded), 1)).copy()
    else:
        future = model.simulate(case["executions"], case["horizon"], rng=random.Random(case["execution_seed"])).cells
    events = _encoded_events(result["path"], future, width)
    record = {
        "status": "ok", "method": method, "path": result["path"], "steps": result["steps"],
        "forecast_total_conflicts": result["forecast_total_conflicts"],
        "forecast_expected_conflicts": result["forecast_expected_conflicts"],
        "preprocessing_seconds": preprocessing_seconds, "planner_wall_seconds": planning_seconds,
        "forecast_inclusive_seconds": total_seconds, "peak_rss_bytes": peak_rss,
        "import_peak_rss_bytes": baseline_rss, "incremental_peak_rss_bytes": max(0, peak_rss - baseline_rss),
        "counts_sha256": count_hash, "execution_sha256": _digest(future.tobytes()),
        "heldout_events": events.tolist(), "heldout_success_rate": float(np.mean(events == 0)),
        "heldout_mean_events": float(np.mean(events)), "path_revisits": len(result["path"]) - len(set(map(tuple, result["path"]))),
    }
    for key in ("dp_seconds", "states_created", "peak_layer_states", "transitions_considered", "history_vertices",
                "compact_states", "count_bytes", "layout_bytes", "parent_bytes", "traceback_bytes"):
        if key in result:
            record[key] = result[key]
    json.dump(record, sys.stdout)
    sys.stdout.write("\n")


def _run(case, method, timeout):
    started = time.perf_counter()
    try:
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"],
                                 input=json.dumps({"case": case, "method": method}),
                                 capture_output=True, text=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "method": method, "timeout_seconds": timeout,
                "process_wall_seconds": time.perf_counter() - started}
    if process.returncode:
        return {"status": "failed", "method": method, "returncode": process.returncode,
                "stderr": process.stderr, "process_wall_seconds": time.perf_counter() - started}
    result = json.loads(process.stdout)
    result["process_wall_seconds"] = time.perf_counter() - started
    return result


def _prewarm():
    from risk_aware_dp import HumanForecaster, plan_from_compact_counts, prepare_layout
    layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=2)
    model = HumanForecaster((2, 2), [], [(1, 0)], [(0, 1)])
    counts = model.simulate_counts(1, 2, layout=layout, rng=random.Random(0))
    plan_from_compact_counts(counts)
    model.simulate(1, 2, rng=random.Random(1))


def _paired(case, records):
    left, right = records["revisits"], records["no_revisit"]
    if left["status"] != "ok" or right["status"] != "ok":
        return {"status": "incomplete"}
    if left["counts_sha256"] != right["counts_sha256"] or left["execution_sha256"] != right["execution_sha256"]:
        raise AssertionError("paired algorithms did not receive identical forecasts and held-out executions")
    delta_cost = right["forecast_total_conflicts"] - left["forecast_total_conflicts"]
    if delta_cost < 0:
        raise AssertionError("restricted route set beat unrestricted optimum")
    if right["path_revisits"]:
        raise AssertionError("no-revisit comparator returned a revisit")
    if left["path_revisits"] == 0 and delta_cost:
        raise AssertionError("simple unrestricted optimum missing from restricted route set")
    if left["path_revisits"] == 0 and left["path"] != right["path"]:
        raise AssertionError("equal simple optimum did not preserve deterministic tie")
    paired = {
        "status": "ok", "same_forecasts_and_executions": True,
        "forecast_total_cost_gap": delta_cost,
        "forecast_expected_cost_gap": delta_cost / case["scenarios"],
        "heldout_success_difference": left["heldout_success_rate"] - right["heldout_success_rate"],
        "heldout_mean_event_reduction": right["heldout_mean_events"] - left["heldout_mean_events"],
        "same_path": left["path"] == right["path"],
    }
    full = records.get("full_visited")
    if full and full["status"] == "ok":
        equality = {key: full[key] == right[key] for key in ("path", "steps", "forecast_total_conflicts")}
        paired["full_reference_exact"] = equality
        if not all(equality.values()):
            raise AssertionError(f"bounded-history and full-history algorithms disagree: {equality}")
    return paired


def summarize(cases, bootstraps=2000):
    import numpy as np
    complete = [case for case in cases if case["family"] != "constructed" and case["paired"]["status"] == "ok"]
    groups = defaultdict(list)
    for case in complete:
        groups[(case["family"], case["size"], case["humans"], case["slack"])].append(case)
    table = []
    for (family, size, humans, slack), group in sorted(groups.items()):
        metrics = {
            "family": family, "size": size, "humans": humans, "slack": slack, "scenes": len(group),
            "strict_cost_improvements": sum(case["paired"]["forecast_total_cost_gap"] > 0 for case in group),
            "revisiting_optima": sum(case["records"]["revisits"]["path_revisits"] > 0 for case in group),
            "mean_forecast_cost_gap": float(np.mean([case["paired"]["forecast_expected_cost_gap"] for case in group])),
            "mean_success_difference": float(np.mean([case["paired"]["heldout_success_difference"] for case in group])),
            "mean_event_reduction": float(np.mean([case["paired"]["heldout_mean_event_reduction"] for case in group])),
        }
        for method in ("revisits", "no_revisit", "full_visited"):
            available = [case["records"][method] for case in group if method in case["records"] and case["records"][method]["status"] == "ok"]
            if available:
                metrics[method] = {"median_planner_seconds": float(np.median([r["planner_wall_seconds"] for r in available])),
                                   "max_peak_rss_bytes": max(r["peak_rss_bytes"] for r in available),
                                   "median_states_created": float(np.median([r.get("states_created", r.get("compact_states", 0)) for r in available]))}
        table.append(metrics)
    # Cluster bootstrap preserves all slack settings of a scene together. For
    # each fixed family/size, seeds represent independently initialized layouts
    # and prediction/execution batches. Keep nested human counts together too.
    # Stratify by family/size to preserve the experimental mixture. These are
    # finite-synthetic-design uncertainty
    # summaries, not population collision guarantees.
    strata = defaultdict(lambda: defaultdict(list))
    for case in complete:
        strata[(case["family"], case["size"])][case["scene_seed"]].append(case["paired"]["heldout_success_difference"])
    rng = np.random.default_rng(20261108)
    draws = []
    if complete:
        for _ in range(bootstraps):
            values = []
            for scenes in strata.values():
                clusters = list(scenes.values())
                for index in rng.integers(0, len(clusters), size=len(clusters)):
                    values.extend(clusters[int(index)])
            draws.append(float(np.mean(values)))
    success_deltas = [case["paired"]["heldout_success_difference"] for case in complete]
    strict = [case for case in complete if case["paired"]["forecast_total_cost_gap"] > 0]
    ties = [case for case in complete if case["paired"]["forecast_total_cost_gap"] == 0 and not case["paired"]["same_path"]]
    def subgroup(group):
        return {"cases": len(group),
                "mean_success_difference": float(np.mean([case["paired"]["heldout_success_difference"] for case in group])) if group else None,
                "mean_event_reduction": float(np.mean([case["paired"]["heldout_mean_event_reduction"] for case in group])) if group else None,
                "positive_success_differences": sum(case["paired"]["heldout_success_difference"] > 0 for case in group),
                "negative_success_differences": sum(case["paired"]["heldout_success_difference"] < 0 for case in group)}
    return {
        "completed_stochastic_cases": len(complete),
        "incomplete_cases": sum(case["paired"]["status"] != "ok" for case in cases),
        "strict_forecast_cost_improvements": sum(case["paired"]["forecast_total_cost_gap"] > 0 for case in complete),
        "revisiting_optima": sum(case["records"]["revisits"]["path_revisits"] > 0 for case in complete),
        "positive_success_differences": sum(delta > 0 for delta in success_deltas),
        "negative_success_differences": sum(delta < 0 for delta in success_deltas),
        "mean_forecast_cost_gap": float(np.mean([case["paired"]["forecast_expected_cost_gap"] for case in complete])) if complete else None,
        "mean_success_difference": float(np.mean(success_deltas)) if complete else None,
        "scene_cluster_bootstrap_95_interval": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))] if draws else None,
        "bootstrap_replicates": bootstraps, "bootstrap_seed": 20261108,
        "independent_scene_clusters": sum(len(scenes) for scenes in strata.values()),
        "strict_cost_gap_subgroup": subgroup(strict),
        "zero_cost_gap_different_path_subgroup": subgroup(ties),
        "groups": table,
    }


def _source_hashes():
    files = [Path(__file__)] + sorted((ROOT / "src" / "risk_aware_dp").glob("*.py")) + sorted((ROOT / "src" / "risk_aware_dp").glob("*.cpp")) + sorted((ROOT / "src" / "risk_aware_dp").glob("*.hpp"))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=_integers, default=[6, 10])
    parser.add_argument("--slacks", type=_integers, default=[0, 2, 4, 6])
    parser.add_argument("--humans", type=_integers, default=[2, 6])
    parser.add_argument("--seeds", type=_integers, default=list(range(10)))
    parser.add_argument("--families", type=lambda value: value.split(","), default=["open", "chokepoint"])
    parser.add_argument("--scenarios", type=int, default=256)
    parser.add_argument("--executions", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--full-reference", action="store_true")
    parser.add_argument("--no-witness", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        _worker()
        return 0
    if not args.sizes or min(args.sizes) < 3 or not args.humans or min(args.humans) < 1:
        parser.error("sizes must be >=3 and humans >=1")
    if min(args.scenarios, args.executions) < 1 or args.timeout <= 0:
        parser.error("scenarios, executions and timeout must be positive")
    if any(family not in ("open", "chokepoint", "pockets") for family in args.families):
        parser.error("families must be open, chokepoint or pockets")
    import numpy as np
    _prewarm()
    cases = [make_case(size, humans, seed, slack, family, args.scenarios, args.executions)
             for family, size, humans, seed, slack in itertools.product(args.families, args.sizes, args.humans, args.seeds, args.slacks)]
    if not args.no_witness:
        cases.insert(0, witness_case(args.scenarios, args.executions))
    records = []
    raw_path = args.output.with_suffix(".jsonl") if args.output else None
    if raw_path:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text("")
    source_hashes = _source_hashes()
    for index, case in enumerate(cases):
        methods = ["revisits", "no_revisit"]
        if args.full_reference:
            methods.append("full_visited")
        # Alternate execution order; processes remain sequential for isolation.
        if index % 2:
            methods.reverse()
        outcomes = {method: _run(case, method, args.timeout) for method in methods}
        case["execution_order"] = methods
        case["records"] = outcomes
        case["paired"] = _paired(case, outcomes)
        records.append(case)
        if raw_path:
            with raw_path.open("a") as stream:
                stream.write(json.dumps(case) + "\n")
        pair = case["paired"]
        print(f"{index + 1}/{len(cases)} {case['id']}: {pair['status']}, "
              f"cost_gap={pair.get('forecast_expected_cost_gap')}, "
              f"success_delta={pair.get('heldout_success_difference')}", file=sys.stderr, flush=True)
    if _source_hashes() != source_hashes:
        raise RuntimeError("planner or benchmark source changed during measurements; rerun required")
    report = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)],
        "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
        "source_sha256": source_hashes,
        "protocol": {
            "information": "identical compact integer vertex and same-human reverse-edge forecast counts; hashes checked",
            "constraints": "fixed routes; four cardinal actions; no waiting/replanning; terminal goal; t=0 excluded",
            "objective": "minimum total forecast collision-event count; earliest arrival then reverse-action order tie",
            "methods": {"revisits": "existing native C++ compact DP (Python fallback if compiler unavailable)",
                        "no_revisit": "Python exact bounded-history DP", "full_visited": "Python exact full-visited-set DP reference"},
            "timing": "one sequential fresh process per method/case; imports/native compilation excluded; preprocessing and planner wall time recorded separately; no repeated timing replicates",
            "memory": "Linux VmHWM before held-out evaluation, including Python/import baseline; raw process peak plus incremental high-water difference",
            "heldout": "same independent-seed forecast-model batch for both routes; zero identity-preserving vertex/swap events means success; all paths finish by deadline",
            "dependence": "scenarios within a batch retain source carryover dependence; independent seeds define scene clusters; no iid trajectory/binomial inference",
            "uncertainty": "descriptive stratified scene-cluster bootstrap, resampling seeds within family/size and keeping all nested human counts and slack settings together; few-scene intervals are descriptive and may degenerate",
            "constructed": "deterministic transient-hazard witness is reported separately and excluded from all stochastic aggregates",
            "timeout_seconds_per_worker": args.timeout,
            "failed_cases": "retained; no silent pruning or fallback of exact comparator",
        },
        "summary": summarize(records), "cases": records,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
        print(f"Saved {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(rendered)
    return int(any(record["status"] != "ok"
                   for case in records for record in case["records"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
