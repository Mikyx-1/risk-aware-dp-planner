#!/usr/bin/env python3
"""Compare forecast-inclusive peak memory and exact dense/compact results.

Each measured call runs in a fresh Python process. Native libraries are compiled
and cached before measurement; Python imports are outside elapsed time. Linux
VmHWM measures the executed worker's peak; ru_maxrss is also recorded but may
inherit its parent's resident memory floor. Peak RSS includes imports and is
reported without subtraction. Incremental high-water RSS is a noisier measure.

Example:
    python benchmark_memory.py --sizes 20,40,80 --humans 8,32 \
        --scenarios 1000 --output comparison_runs/memory_benchmark.json
"""
from __future__ import annotations

import argparse
from collections import deque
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


def _integers(value, *, positive=True):
    try:
        numbers = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if positive and (not numbers or any(number < 1 for number in numbers)):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return numbers


def _rusage_rss_bytes():
    """ru_maxrss is bytes on macOS, KiB on Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _rss_bytes():
    """Avoid Linux ru_maxrss's pre-exec inherited high-water memory floor."""
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return _rusage_rss_bytes()


def _shortest_distance(size, obstacles):
    goal = (size - 1, size - 1)
    pending = deque([((0, 0), 0)])
    seen = {(0, 0)}
    while pending:
        (x, y), distance = pending.popleft()
        if (x, y) == goal:
            return distance
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            cell = x + dx, y + dy
            if (0 <= cell[0] < size and 0 <= cell[1] < size
                    and cell not in seen and cell not in obstacles):
                seen.add(cell)
                pending.append((cell, distance + 1))
    raise AssertionError("benchmark corridor must remain connected")


def make_case(size, humans, scenarios, seed, slack, obstacle_density, allow_wait):
    """Build fixed inputs, reserving a boundary corridor for robot feasibility."""
    rng = random.Random(seed)
    corridor = {(x, 0) for x in range(size)} | {(size - 1, y) for y in range(size)}
    possible = [(x, y) for y in range(size) for x in range(size)
                if (x, y) not in corridor]
    obstacle_count = min(len(possible), int(size * size * obstacle_density))
    obstacles = set(rng.sample(possible, obstacle_count))
    legal = [(x, y) for y in range(size) for x in range(size)
             if (x, y) not in obstacles]
    if humans > len(legal):
        raise ValueError(f"{humans} humans exceed {len(legal)} traversable cells")
    starts, goals = rng.sample(legal, humans), rng.sample(legal, humans)
    shortest = _shortest_distance(size, obstacles)
    arguments = {
        "shape": [size, size],
        "obstacles": sorted(obstacles),
        "start": [0, 0],
        "goal": [size - 1, size - 1],
        "human_starts": starts,
        "human_goals": goals,
        "scenarios": scenarios,
        "horizon": shortest + slack,
        "seed": seed,
        "allow_wait": allow_wait,
    }
    return {
        "id": f"{size}x{size}_k{humans}_n{scenarios}_s{seed}",
        "shape": [size, size],
        "humans": humans,
        "human_density": humans / len(legal),
        "scenarios": scenarios,
        "seed": seed,
        "slack": slack,
        "horizon": shortest + slack,
        "shortest_distance": shortest,
        "obstacles": len(obstacles),
        "obstacle_density": len(obstacles) / (size * size),
        "allow_wait": allow_wait,
        "input_sha256": hashlib.sha256(json.dumps(arguments, sort_keys=True).encode()).hexdigest(),
        "arguments": arguments,
    }


def _worker():
    import numpy  # noqa: F401 -- import outside measured work
    from risk_aware_dp import plan

    request = json.load(sys.stdin)
    baseline = _rss_bytes()
    before = time.perf_counter()
    result = plan(**request["arguments"], backend=request["backend"])
    elapsed = time.perf_counter() - before
    peak = _rss_bytes()
    record = {
        "backend": request["backend"],
        "elapsed_seconds": elapsed,
        "peak_rss_bytes": peak,
        "import_baseline_peak_rss_bytes": baseline,
        "incremental_peak_rss_bytes": max(0, peak - baseline),
        "ru_maxrss_bytes": _rusage_rss_bytes(),
        "path": result["path"],
        "steps": result["steps"],
        "forecast_total_conflicts": result["forecast_total_conflicts"],
        "forecast_expected_conflicts": result["forecast_expected_conflicts"],
    }
    for key in ("forecasting_seconds", "histogram_seconds", "dp_seconds", "layout_seconds",
                "compact_states", "sparse_states", "state_count", "histogram_bytes",
                "count_bytes", "layout_bytes", "parent_bytes", "dp_working_bytes",
                "consumed_uniforms"):
        if key in result:
            record[key] = result[key]
    json.dump(record, sys.stdout)
    sys.stdout.write("\n")


def _run(arguments, backend):
    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
        input=json.dumps({"arguments": arguments, "backend": backend}),
        capture_output=True, text=True, check=False,
    )
    if process.returncode:
        raise RuntimeError(f"{backend} worker failed ({process.returncode}):\n{process.stderr}")
    return json.loads(process.stdout)


def _prewarm():
    from risk_aware_dp import plan

    tiny = dict(shape=(2, 2), obstacles=[], start=(0, 0), goal=(1, 1),
                human_starts=[(0, 1)], human_goals=[(1, 0)],
                scenarios=1, horizon=2, seed=0)
    for backend in ("dense", "compact"):
        plan(**tiny, backend=backend)


def _source_digest():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src" / "risk_aware_dp").glob("*")):
        if path.is_file() and path.suffix in (".py", ".cpp", ".hpp"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=_integers, default=[20, 40])
    parser.add_argument("--humans", type=_integers, default=[8, 24])
    parser.add_argument("--seeds", type=lambda value: _integers(value, positive=False), default=[7])
    parser.add_argument("--scenarios", type=int, default=256)
    parser.add_argument("--slack", type=int, default=4)
    parser.add_argument("--obstacle-density", type=float, default=0.1)
    parser.add_argument("--allow-wait", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        _worker()
        return 0
    if args.scenarios < 1 or args.slack < 0 or not 0 <= args.obstacle_density <= 1:
        parser.error("scenarios must be positive; slack nonnegative; obstacle density in [0, 1]")
    import numpy as np

    _prewarm()
    results = []
    equality_keys = ("path", "steps", "forecast_total_conflicts", "forecast_expected_conflicts")
    for index, (size, humans, seed) in enumerate(itertools.product(args.sizes, args.humans, args.seeds)):
        case = make_case(size, humans, args.scenarios, seed, args.slack,
                         args.obstacle_density, args.allow_wait)
        arguments = case.pop("arguments")
        # Alternate ordering to reduce a fixed warm-machine ordering bias.
        order = ("dense", "compact") if index % 2 == 0 else ("compact", "dense")
        records = {backend: _run(arguments, backend) for backend in order}
        dense, compact = records["dense"], records["compact"]
        equality = {key: dense[key] == compact[key] for key in equality_keys}
        case.update({
            "execution_order": list(order),
            "dense": dense,
            "compact": compact,
            "exact_agreement": equality,
            "all_exact": all(equality.values()),
            "peak_rss_reduction_fraction": 1 - compact["peak_rss_bytes"] / dense["peak_rss_bytes"],
            "dense_over_compact_peak_rss": dense["peak_rss_bytes"] / compact["peak_rss_bytes"],
            "dense_over_compact_elapsed": dense["elapsed_seconds"] / compact["elapsed_seconds"],
        })
        results.append(case)
        print(f"{case['id']}: exact={case['all_exact']}, "
              f"RSS dense={dense['peak_rss_bytes'] / 2**20:.1f} MiB "
              f"compact={compact['peak_rss_bytes'] / 2**20:.1f} MiB, "
              f"time dense={dense['elapsed_seconds']:.3f}s "
              f"compact={compact['elapsed_seconds']:.3f}s", file=sys.stderr, flush=True)
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "source_sha256": _source_digest(),
        "method": {
            "isolation": "fresh subprocess per case and backend",
            "timing": "wall time of public plan call including model construction, forecasting, histograms, layout and DP",
            "native_cache": "prewarmed before worker launch; compile time excluded",
            "memory": "Linux /proc/self/status VmHWM (other platforms: ru_maxrss); worker high-water RSS including interpreter/import baseline",
            "ru_maxrss": "also recorded; on Linux this can inherit the launching parent's resident memory floor across exec",
            "incremental_memory": "peak RSS minus import high-water RSS; noisy and may underestimate incremental allocations",
            "map": "deterministic random obstacles with reserved boundary corridor; independent sampled distinct human starts and goals",
            "objective": "integer vertex plus same-human cardinal swap event counts; exact path and arrival-time agreement",
            "replicates": "one fresh process per backend/case; multiple seeds vary inputs, not timing replicates",
        },
        "cases": results,
        "all_exact": all(case["all_exact"] for case in results),
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
        print(f"Saved {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(rendered)
    return 0 if report["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
