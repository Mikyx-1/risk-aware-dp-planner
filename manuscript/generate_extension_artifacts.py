"""Validate frozen extension records and generate standalone manuscript inputs.

Run from any directory. This reads retained reports, never reruns simulations,
and does not require planner modules or third-party Python packages. The checked
in TeX outputs let the paper compile without the optional local JSON evidence.
Source digests identify the reports used, not the current planner revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
REPORTS = (
    "memory_benchmark", "adaptive_benchmark_256", "adaptive_benchmark_2000",
    "adaptive_benchmark", "adaptive_certificate_audit", "revisit_benchmark",
    "revisit_pockets", "revisit_full_reference", "revisit_scaling",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def equal(actual: float, expected: float, label: str) -> None:
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            f"{label}: recomputed {actual!r}, stored {expected!r}")


def adaptive_summary(report: dict) -> dict:
    rows = report["rows"]
    require(bool(rows), "empty adaptive report")
    cap = report["design"]["max_scenarios"]
    require(report["sources_unchanged_during_run"], "adaptive source changed during run")
    require(report["sources_sha256"] == report["sources_sha256_at_finish"],
            "adaptive source digests disagree")
    for row in rows:
        fixed, adaptive = row["fixed"], row["adaptive"]
        require(row["prefix_verified"] and row["prefix_optimum_verified"],
                "adaptive forecast-prefix/optimum check failed")
        require(fixed["protocol"] == adaptive["protocol"] == "independent_reset_scenarios_v1",
                "adaptive population certificate requires reset scenarios")
        require(fixed["forecast_scenarios"] == cap, "fixed budget disagrees with design")
        require(0 < adaptive["forecast_scenarios"] <= cap, "invalid adaptive budget")
        require(adaptive["forecast_scenarios"] in adaptive["checkpoint_schedule"],
                "adaptive stop is outside declared schedule")
        require(bool(adaptive["certified"]) == (adaptive["certificate_gap"] <= row["epsilon"]),
                "adaptive certificate status disagrees with reported bound")
        require(adaptive["certified"] or adaptive["forecast_scenarios"] == cap,
                "uncertified result stopped before its cap")
        for method in (fixed, adaptive):
            equal(method["wall_seconds_median"], median(method["wall_seconds_samples"]),
                  "per-record median time")
        equal(row["forecast_fraction"], adaptive["forecast_scenarios"] / cap, "forecast fraction")
        equal(row["heldout_success_difference"],
              adaptive["heldout_success_rate"] - fixed["heldout_success_rate"], "success difference")
    summary = {
        "cases": len(rows),
        "certified_cases": sum(r["adaptive"]["certified"] for r in rows),
        "early_stops": sum(r["adaptive"]["forecast_scenarios"] < cap for r in rows),
        "mean_forecast_fraction": mean(r["adaptive"]["forecast_scenarios"] / cap for r in rows),
        "ratio_of_total_median_times": sum(r["adaptive"]["wall_seconds_median"] for r in rows)
        / sum(r["fixed"]["wall_seconds_median"] for r in rows),
        "mean_heldout_success_difference": mean(r["heldout_success_difference"] for r in rows),
    }
    for key, value in summary.items():
        equal(value, report["summary"][key], f"adaptive {cap}: {key}")
    return dict(summary, cap=cap)


def revisit_summary(report: dict) -> dict:
    rows = [c for c in report["cases"] if c["family"] != "constructed"]
    require(bool(rows), "empty revisit report")
    for case in report["cases"]:
        require(case["paired"]["status"] == "ok", "failed revisit pair")
        records = case["records"]
        a, b = records["revisits"], records["no_revisit"]
        require(all(r["status"] == "ok" for r in records.values()), "failed revisit worker")
        require(len({r["counts_sha256"] for r in records.values()}) == 1,
                "revisit forecasts are not paired")
        require(len({r["execution_sha256"] for r in records.values()}) == 1,
                "revisit executions are not paired")
        require(b["path_revisits"] == 0 and len({tuple(v) for v in b["path"]}) == len(b["path"]),
                "restricted solver returned a revisit")
        cost_gap = b["forecast_total_conflicts"] - a["forecast_total_conflicts"]
        require(cost_gap >= 0, "restriction improved exact empirical optimum")
        equal(case["paired"]["forecast_expected_cost_gap"], cost_gap / case["scenarios"],
              "paired forecast cost gap")
        for record in records.values():
            events = record["heldout_events"]
            require(len(events) == case["executions"], "held-out execution count differs")
            equal(record["heldout_success_rate"], sum(x == 0 for x in events) / len(events),
                  "held-out success from retained event array")
        equal(case["paired"]["heldout_success_difference"],
              a["heldout_success_rate"] - b["heldout_success_rate"], "revisit success difference")
        if "full_visited" in records:
            full = records["full_visited"]
            require(all(full[k] == b[k] for k in ("path", "steps", "forecast_total_conflicts")),
                    "bounded history disagrees with independent full-history reference")
    summary = {
        "completed_stochastic_cases": len(rows),
        "strict_forecast_cost_improvements": sum(c["paired"]["forecast_total_cost_gap"] > 0 for c in rows),
        "mean_forecast_cost_gap": mean(c["paired"]["forecast_expected_cost_gap"] for c in rows),
        "mean_success_difference": mean(c["paired"]["heldout_success_difference"] for c in rows),
    }
    for key, value in summary.items():
        equal(value, report["summary"][key], f"revisit {key}")
    return summary


def generate(evidence: Path) -> dict[str, str]:
    reports, comments = {}, ["% Generated by generate_extension_artifacts.py; do not edit."]
    for name in REPORTS:
        path = evidence / f"{name}.json"
        data = path.read_bytes()
        reports[name] = json.loads(data)
        comments.append(f"% {path.name} SHA256 {hashlib.sha256(data).hexdigest()}")
    header = "\n".join(comments) + "\n"
    memory = reports["memory_benchmark"]
    require(memory["all_exact"], "memory report contains an inexact case")
    for case in memory["cases"]:
        require(case["all_exact"] and all(case["exact_agreement"].values()), "memory exactness check failed")
        require(all(case["dense"][k] == case["compact"][k] for k in (
            "path", "steps", "forecast_total_conflicts", "forecast_expected_conflicts")),
            "memory backend route/cost disagreement")
    largest = max(memory["cases"], key=lambda c: (math.prod(c["shape"]), c["humans"], c["scenarios"]))
    adaptive = [adaptive_summary(reports[name]) for name in (
        "adaptive_benchmark_256", "adaptive_benchmark_2000", "adaptive_benchmark")]
    revisits = {name: revisit_summary(reports[name]) for name in (
        "revisit_benchmark", "revisit_pockets", "revisit_full_reference", "revisit_scaling")}
    audit = reports["adaptive_certificate_audit"]
    histories = [r for c in audit["cases"] for r in c["records"]]
    require(all(c["population_dp_matches_exhaustive_rational_cost"] and
                c["every_route_histogram_matches_direct_events"] for c in audit["cases"]),
            "audit population reference disagreement")
    audit_values = {
        "case_seed_runs": len(histories),
        "scheduled_checks": sum(len(r["checks"]) for r in histories),
        "false_certifications": sum(o["false_certification"] for r in histories for o in r["outcomes"]),
    }
    for key, value in audit_values.items():
        equal(value, audit["summary"][key], f"exact-population audit {key}")
    primary, pocket = revisits["revisit_benchmark"], revisits["revisit_pockets"]
    high = adaptive[-1]
    loose_rows = [r for r in reports["adaptive_benchmark"]["rows"] if r["epsilon"] == 0.5]
    require(bool(loose_rows), "missing predeclared loose-tolerance subgroup")
    loose_forecast_fraction = mean(r["adaptive"]["forecast_scenarios"] / high["cap"] for r in loose_rows)
    loose_time_ratio = sum(r["adaptive"]["wall_seconds_median"] for r in loose_rows) / sum(
        r["fixed"]["wall_seconds_median"] for r in loose_rows)
    equal(loose_forecast_fraction, reports["adaptive_benchmark"]["summary"]["by_epsilon"]["0.5"]["mean_forecast_fraction"],
          "loose-tolerance forecast fraction")
    equal(loose_time_ratio, reports["adaptive_benchmark"]["summary"]["by_epsilon"]["0.5"]["ratio_of_total_median_times"],
          "loose-tolerance aggregate time ratio")
    macros = {
        "ExtMemoryCases": str(len(memory["cases"])),
        "ExtMemoryDenseMiB": f'{largest["dense"]["peak_rss_bytes"] / 2**20:.1f}',
        "ExtMemoryCompactMiB": f'{largest["compact"]["peak_rss_bytes"] / 2**20:.1f}',
        "ExtAdaptiveForecastSaved": f'{100 * (1-high["mean_forecast_fraction"]):.2f}',
        "ExtAdaptiveTimeSaved": f'{100 * (1-high["ratio_of_total_median_times"]):.2f}',
        "ExtAdaptiveCertified": str(high["certified_cases"]),
        "ExtAdaptiveRecords": str(high["cases"]),
        "ExtAdaptiveLooseForecastSaved": f'{100 * (1-loose_forecast_fraction):.2f}',
        "ExtAdaptiveLooseTimeSaved": f'{100 * (1-loose_time_ratio):.2f}',
        "ExtAdaptiveSuccessChange": f'{100 * high["mean_heldout_success_difference"]:+.4f}',
        "ExtRevisitStrict": str(primary["strict_forecast_cost_improvements"]),
        "ExtRevisitCases": str(primary["completed_stochastic_cases"]),
        "ExtRevisitSuccessGain": f'{100 * primary["mean_success_difference"]:.4f}',
        "ExtRevisitCostGap": f'{primary["mean_forecast_cost_gap"]:.6f}',
        "ExtPocketStrict": str(pocket["strict_forecast_cost_improvements"]),
        "ExtPocketCases": str(pocket["completed_stochastic_cases"]),
        "ExtPocketSuccessGain": f'{100 * pocket["mean_success_difference"]:.4f}',
        "ExtAuditRuns": str(audit_values["case_seed_runs"]),
        "ExtAuditChecks": str(audit_values["scheduled_checks"]),
        "ExtAuditFalseCertifications": str(audit_values["false_certifications"]),
    }
    numbers = header + "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in macros.items())
    summary = header + r"""\begin{table}[t]
\caption{Extension evidence; studies have separate protocols. Time changes include forecasting; success changes are percentage points (pp).}
\label{tab:extensions}
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrr}
\toprule
\multicolumn{4}{l}{Exact memory, $80\!\times\!80$, $K=32$, $M=1000$:}\\
\multicolumn{4}{l}{Dense \ExtMemoryDenseMiB\ $\to$ compact \ExtMemoryCompactMiB\ MiB; identical route/cost.}\\
\midrule
Adaptive cap & Forecasts saved & Time change & Certified\\
"""
    for row in adaptive:
        summary += f'{row["cap"]:,} & {100*(1-row["mean_forecast_fraction"]):.2f}\\% & '
        summary += f'{100*(row["ratio_of_total_median_times"]-1):+.2f}\\% & '
        summary += f'{row["certified_cases"]}/{row["cases"]}\\\\\n'
    summary += r"""\midrule
Revisit study & Strict cost gains & \multicolumn{2}{r}{Success change (pp)}\\
Primary & \ExtRevisitStrict/\ExtRevisitCases & \multicolumn{2}{r}{$+\ExtRevisitSuccessGain$}\\
Exploratory pockets & \ExtPocketStrict/\ExtPocketCases & \multicolumn{2}{r}{$+\ExtPocketSuccessGain$}\\
\bottomrule
\end{tabular}
\end{table}
"""
    memory_table = header + r"""\begin{table}[t]
\caption{Fresh-process memory study. All six cases preserve exact paths, integer costs, arrival times and deterministic ties.}
\label{tab:extension-memory}
\centering\footnotesize
\begin{tabular}{rrrrrr}
\toprule
Side & Humans & \multicolumn{2}{c}{Peak RSS (MiB)} & \multicolumn{2}{c}{Pipeline (s)}\\
 & & Dense & Compact & Dense & Compact\\
\midrule
"""
    for row in memory["cases"]:
        memory_table += f'{row["shape"][0]} & {row["humans"]}'
        memory_table += ''.join(f' & {row[m]["peak_rss_bytes"]/2**20:.2f}' for m in ("dense", "compact"))
        memory_table += ''.join(f' & {row[m]["elapsed_seconds"]:.4f}' for m in ("dense", "compact"))
        memory_table += r"\\" + "\n"
    memory_table += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return {"extension_numbers.tex": numbers, "extension_summary_table.tex": summary,
            "extension_memory_table.tex": memory_table}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=HERE.parent / "docs")
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated")
    parser.add_argument("--check", action="store_true", help="validate evidence and compare outputs without writing")
    args = parser.parse_args()
    outputs = generate(args.evidence_dir)
    if not args.check:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        target = args.output_dir / name
        if args.check:
            require(target.read_text() == content, f"stale generated input: {target}")
        else:
            target.write_text(content)
    print(f"Validated {len(REPORTS)} frozen reports; {'checked' if args.check else 'wrote'} {len(outputs)} TeX inputs.")


if __name__ == "__main__":
    main()
