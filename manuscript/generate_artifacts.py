#!/usr/bin/env python3
"""Regenerate manuscript tables, figures, and numbers from frozen trial data.

This script does not run or modify a planner. All experiment inputs remain in
data/. Assertions check coverage, paired protocol, and raw-to-summary agreement.
"""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics as st

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
GEN = HERE / "generated"
METHODS = ("candidate", "astar", "mdp", "rrt", "mprl")
NAMES = dict(candidate="DP", astar="A*", mdp="MDP", rrt="RRT*", mprl="MPRL-R")


def read_csv(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def best_values(values, spec, *, higher=False, eligible=None):
    """Format a metric and bold all displayed ties for its best eligible value."""
    formatted = [format(value, spec) for value in values]
    eligible = [True] * len(values) if eligible is None else eligible
    candidates = [float(value) for value, include in zip(formatted, eligible) if include]
    if not candidates:
        return formatted
    best = (max if higher else min)(candidates)
    return [rf"\textbf{{{value}}}" if include and float(value) == best else value
            for value, include in zip(formatted, eligible)]


def tex_table(name, caption, label, spec, headings, lines, wide=False, note=""):
    env = "table*" if wide else "table"
    text = [rf"\begin{{{env}}}[t]", rf"\caption{{{caption}}}",
            rf"\label{{{label}}}", r"\centering\footnotesize",
            r"\setlength{\tabcolsep}{3.2pt}", rf"\begin{{tabular}}{{{spec}}}",
            r"\toprule", headings + r"\\", r"\midrule"]
    text.extend(line + r"\\" for line in lines)
    text.extend([r"\bottomrule", r"\end{tabular}"])
    if note:
        text.append(r"\par\smallskip\begin{minipage}{0.98\linewidth}\footnotesize "
                    + note + r"\end{minipage}")
    text.append(rf"\end{{{env}}}")
    (GEN / name).write_text("\n".join(text) + "\n")


def main():
    GEN.mkdir(exist_ok=True)
    with gzip.open(DATA / "paper_repaired_trials.jsonl.gz", "rb") as stream:
        raw_bytes = stream.read()
    trials = [json.loads(line) for line in raw_bytes.splitlines()]
    manifest = json.loads((DATA / "paper_repaired_manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert hashlib.sha256(raw_bytes).hexdigest() == manifest["trials_sha256"]
    configs = manifest["config"]["configurations"]
    assert len(trials) == 800 and len(configs) == 8
    assert manifest["config"]["workers"] == 1
    assert manifest["config"]["mprl_variant"] == "repaired"
    assert not manifest["config"].get("baseline_cache")
    assert not manifest["config"].get("smoke")
    assert len({(r["configuration_id"], r["seed"]) for r in trials}) == 800
    by = {c: [r for r in trials if r["configuration_id"] == c] for c in configs}
    for i, c in enumerate(configs):
        assert len(by[c]) == 100
        assert {r["seed"] for r in by[c]} == set(range(20261105 + 100*i, 20261205 + 100*i))
    assert all(r["world_protocol"] == "independent_rng_source_carryover_v1"
               and r["mprl_variant"] == "repaired"
               and r["all_paths_selected_before_execution"] for r in trials)
    primary = read_csv("paper_repaired.csv")
    available = [r for r in primary if r["availability"] == "available"]
    assert len(available) == 40
    assert all(r["timing_source"] == "fresh" and r["timing_mode"] == "sequential"
               and r["study_status"] == "complete" for r in available)

    aggregates = {}
    per_config = {}
    for c in configs:
        per_config[c] = {}
        for method in METHODS:
            rr = [r["results"][method] for r in by[c]]
            old = next(r for r in available if r["configuration_id"] == c
                       and r["method"] == ("MPRL (repaired)" if method == "mprl" else NAMES[method]))
            calc = {
                "physical_success_pct": 100*st.mean(r["physical"]["success"] for r in rr),
                "goal_completion_pct": 100*st.mean(r["physical"]["reached_goal"] for r in rr),
                "mean_physical_events": st.mean(r["physical"]["conflicts"] for r in rr),
                "mean_planning_time_s": st.mean(r["planning_wall_seconds"] for r in rr),
            }
            for key, value in calc.items():
                assert abs(float(old[key]) - value) < 1e-10, (c, method, key)
            per_config[c][method] = old
    for method in METHODS:
        rr = [r["results"][method] for r in trials]
        complete = [r for r in rr if r["physical"]["reached_goal"]]
        aggregates[method] = {
            "safe_success_pct": 100*st.mean(r["physical"]["success"] for r in rr),
            "completion_pct": 100*st.mean(r["physical"]["reached_goal"] for r in rr),
            "mean_events": st.mean(r["physical"]["conflicts"] for r in rr),
            "mean_completed_steps": st.mean(r["path_steps"] for r in complete) if complete else None,
            "mean_planning_seconds": st.mean(r["planning_wall_seconds"] for r in rr),
            "failures": dict(Counter(r["status"] for r in rr)),
        }
    dp = aggregates["candidate"]
    mprl = aggregates["mprl"]
    dp["mean_selection_seconds"] = st.mean(r["results"]["candidate"]["selection_wall_seconds"] for r in trials)
    dp["mean_forecast_seconds"] = st.mean(r["results"]["candidate"]["shared_forecast_wall_seconds"] for r in trials)

    # Paired, stratified percentile bootstrap of differences. A multinomial
    # draw over the observed paired differences is the empirical bootstrap.
    rng = np.random.default_rng(20261107)
    paired = {}
    replicates = 10000
    for baseline in METHODS[1:]:
        success_draws, event_draws = [], []
        for c in configs:
            rs = by[c]
            sd = np.array([int(r["results"]["candidate"]["physical"]["success"])
                           - int(r["results"][baseline]["physical"]["success"]) for r in rs])
            counts = np.bincount(sd + 1, minlength=3)
            draw = rng.multinomial(100, counts/100, size=replicates)
            success_draws.append((draw[:, 2] - draw[:, 0])/100)
            ed = np.array([r["results"][baseline]["physical"]["conflicts"]
                           - r["results"]["candidate"]["physical"]["conflicts"] for r in rs])
            values, counts = np.unique(ed, return_counts=True)
            draw = rng.multinomial(100, counts/100, size=replicates)
            event_draws.append((draw @ values)/100)
        paired[baseline] = {
            "success_difference_pp": dp["safe_success_pct"] - aggregates[baseline]["safe_success_pct"],
            "success_95_percentile_pp": np.quantile(np.mean(success_draws, axis=0)*100, [.025, .975]).tolist(),
            "event_reduction": aggregates[baseline]["mean_events"] - dp["mean_events"],
            "event_reduction_95_percentile": np.quantile(np.mean(event_draws, axis=0), [.025, .975]).tolist(),
        }
    comparison = paired["mprl"]
    sc = comparison["success_95_percentile_pp"]
    ec = comparison["event_reduction_95_percentile"]
    macros = {
        "DPSuccess": f'{dp["safe_success_pct"]:.3f}\\%',
        "DPEvents": f'{dp["mean_events"]:.5f}',
        "DPCompletion": f'{dp["completion_pct"]:.3f}\\%',
        "MPRLSuccess": f'{mprl["safe_success_pct"]:.3f}\\%',
        "MPRLEvents": f'{mprl["mean_events"]:.5f}',
        "MPRLCompletion": f'{mprl["completion_pct"]:.3f}\\%',
        "SuccessGain": f'{comparison["success_difference_pp"]:.3f}',
        "SuccessCI": f'[{sc[0]:.3f}, {sc[1]:.3f}]',
        "EventReduction": f'{comparison["event_reduction"]:.5f}',
        "EventCI": f'[{ec[0]:.5f}, {ec[1]:.5f}]',
        "DPTime": f'{dp["mean_planning_seconds"]:.5f}',
        "DPSelection": f'{dp["mean_selection_seconds"]:.5f}',
        "MPRLTime": f'{mprl["mean_planning_seconds"]:.5f}',
        "TimeRatio": f'{mprl["mean_planning_seconds"]/dp["mean_planning_seconds"]:.2f}\\ensuremath{{\\times}}',
        "ForecastShare": f'{100*dp["mean_forecast_seconds"]/dp["mean_planning_seconds"]:.1f}\\%',
    }
    (GEN / "numbers.tex").write_text("% Generated; run generate_artifacts.py.\n" +
        "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")

    lines = []
    for c in configs:
        row = per_config[c]["candidate"]
        label = rf'${row["map_rows"]}\times{row["map_cols"]}$'
        human = row["K"] + (r" (crossing)" if c.startswith("table4_") else "")
        numbers = []
        for m in METHODS:
            d = per_config[c][m]
            numbers.extend([f'{float(d["physical_success_pct"]):.0f}', f'{float(d["mean_physical_events"]):.2f}'])
        lines.append(" & ".join([label, human, row["horizon"], *numbers]))
    headings = r"Grid & $K$ & $T$ & \multicolumn{2}{c}{DP} & \multicolumn{2}{c}{A*} & \multicolumn{2}{c}{MDP} & \multicolumn{2}{c}{RRT*} & \multicolumn{2}{c}{MPRL-R}\\" + "\n" + r" & & & S & C & S & C & S & C & S & C & S & C"
    tex_table("main_table.tex", "Fresh paired outcomes on the eight published configurations (100 trials each)",
              "tab:main", "llr"+"rr"*5, headings, lines, wide=True,
              note="S: collision-free goal success (\\%); C: mean physical collision events per trial. Unsuccessful plans remain in denominators. All methods use the same execution within each trial. MPRL-R denotes repaired MPRL.")

    lines = []
    for m in METHODS:
        d = aggregates[m]
        lines.append(f'{NAMES[m]} & {d["safe_success_pct"]:.3f} & {d["completion_pct"]:.3f} & {d["mean_events"]:.5f} & {d["mean_planning_seconds"]:.5f}')
    tex_table("aggregate_table.tex", "Fresh study aggregates over 800 trials per method",
              "tab:aggregate", "lrrrr", r"Method & Success (\%) & Goal (\%) & Events & Time (s)", lines,
              note="Each of eight fixed configurations receives equal weight. Goal: completion with or without collision. Time includes the method-specific planning scope described in the supplementary experimental protocol.")

    scaled = []
    for size in (50, 100):
        for row in read_csv(f"scaled_{size}_repaired.csv"):
            if row["availability"] == "available":
                assert row["mprl_variant"] == "repaired" and row["completed_trials"] == "100"
                scaled.append(row)
    lines = []
    formatted_scaled = {}
    for size in ("50", "100"):
        group = [row for row in scaled if row["map_rows"] == size]
        for key, spec, higher in (("physical_success_pct", ".0f", True),
                                  ("goal_completion_pct", ".0f", True),
                                  ("mean_physical_events", ".2f", False),
                                  ("mean_planning_time_s", ".5f", False)):
            eligible = ([float(row["goal_completion_pct"]) > 0 for row in group]
                        if key == "mean_physical_events" else None)
            formatted_scaled[size, key] = best_values(
                [float(row[key]) for row in group], spec, higher=higher, eligible=eligible)
    indices = {"50": 0, "100": 0}
    for r in scaled:
        size = r["map_rows"]
        index = indices[size]
        indices[size] += 1
        name = "MPRL-R" if r["method"] == "MPRL (repaired)" else r["method"]
        steps = f'{float(r["mean_completed_path_steps"]):.2f}' if r["mean_completed_path_steps"] else "---"
        lines.append(" & ".join([size, name, formatted_scaled[size, "physical_success_pct"][index],
            formatted_scaled[size, "goal_completion_pct"][index],
            formatted_scaled[size, "mean_physical_events"][index], steps,
            formatted_scaled[size, "mean_planning_time_s"][index]]))
    tex_table("scaled_table.tex", "Archived generated-map extensions with ten humans (100 trials per configuration)",
              "tab:scaled", "rlrrrrr", r"Side & Method & Success (\%) & Goal (\%) & Events & Steps & Time (s)",
              lines, wide=True,
              note="Side: square-grid dimension. Steps: completed-route moves only. Bold: highest success/completion and lowest events/time within each map, including ties. Methods with no completed route are ineligible for event minima. On the 100-cell-side map MPRL-R has 100 no-complete-candidate failures, so its zero events do not indicate safe completion. These archived timings are separate from the fresh main study.")

    # Retain a compact, accessible per-method per-trial table as well as full
    # JSON records. This supports independent paired analyses without the code.
    with (GEN / "trial_endpoints.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["configuration_id", "seed", "method", "success", "completed", "events", "status", "steps", "planning_seconds"])
        for r in trials:
            for m in METHODS:
                d = r["results"][m]
                writer.writerow([r["configuration_id"], r["seed"], NAMES[m], d["physical"]["success"],
                    int(d["physical"]["reached_goal"]), d["physical"]["conflicts"], d["status"],
                    d["path_steps"], d["planning_wall_seconds"]])
    output = {"trial_count": 800, "configurations": configs, "aggregates": aggregates,
              "paired_bootstrap": paired, "bootstrap_replicates": replicates, "bootstrap_seed": 20261107,
              "inference_scope": "Exploratory, conditional on fixed layouts; endpoint-wise 95% percentile intervals.",
              "data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.iterdir()) if p.is_file()}}
    (GEN / "analysis.json").write_text(json.dumps(output, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.25))
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    markers = ["o", "s", "^", "D", "v"]
    ks = [2, 4, 6, 8, 10]
    for m, color, marker in zip(METHODS, colors, markers):
        rs = [per_config[f"table5_40x40_k{k}"][m] for k in ks]
        for ax, key in zip(axes, ["physical_success_pct", "mean_physical_events", "mean_planning_time_s"]):
            ax.plot(ks, [float(r[key]) for r in rs], color=color, marker=marker,
                    markersize=3.2, linewidth=1.7 if m == "candidate" else 1, label=NAMES[m])
    for ax in axes:
        ax.set_xlabel("Humans, K")
        ax.set_xticks(ks)
        ax.grid(True, alpha=.22, linewidth=.5)
    axes[0].set_ylabel("Safe goal success (%)")
    axes[0].set_ylim(0, 105)
    axes[1].set_ylabel("Collision events / trial")
    axes[1].set_ylim(bottom=0)
    axes[2].set_ylabel("Allocated planning time (s)")
    axes[2].set_yscale("log")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, .93), w_pad=1.2)
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/density_results.pdf", bbox_inches="tight")
    fig.savefig(HERE / "figures/density_results.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"aggregates": aggregates, "dp_vs_mprl": comparison}, indent=2))


if __name__ == "__main__":
    main()
