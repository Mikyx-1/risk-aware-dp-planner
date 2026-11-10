#!/usr/bin/env python3
"""Build the review-response tables from retained, paired experiment records.

Run after ``generate_artifacts.py``. This script never runs a planner. Raw
records and manifests remain separate from the historical 800-trial study.
"""
from __future__ import annotations

import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import statistics as st

import numpy as np

from generate_artifacts import best_values, tex_table


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
GEN = HERE / "generated"
METHODS = ("dp", "dijkstra", "mprl_reset", "pool_count", "unfiltered_count")
NAMES = dict(dp="DP", dijkstra="TE-Dijkstra", mprl_reset="MPRL-reset",
             pool_count="Pool-count", unfiltered_count="Raw-pool-count")


def load_json(name):
    return json.loads((DATA / name).read_text())


def load_jsonl(name):
    path = DATA / name
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return [json.loads(line) for line in raw.splitlines()], raw


def evaluator_audit():
    trials, raw = load_jsonl("paper_repaired_trials.jsonl.gz")
    manifest = load_json("paper_repaired_manifest.json")
    assert hashlib.sha256(raw).hexdigest() == manifest["trials_sha256"]
    assert len(trials) == 800
    result, lines = {}, []
    for key, name in (("candidate", "DP"), ("mprl", "MPRL-R"), ("astar", "A*"),
                      ("mdp", "MDP"), ("rrt", "RRT*")):
        rows = [trial["results"][key] for trial in trials]
        source_events = [r["source"]["conflicts"] for r in rows]
        stable_events = [r["physical"]["conflicts"] for r in rows]
        item = {
            "trials": len(rows),
            "source_events": sum(source_events),
            "stable_events": sum(stable_events),
            "event_disagreement_trials": sum(a != b for a, b in zip(source_events, stable_events)),
            "undercount_trials": sum(a < b for a, b in zip(source_events, stable_events)),
            "overcount_trials": sum(a > b for a, b in zip(source_events, stable_events)),
            "source_safe_successes": sum(r["source"]["success"] for r in rows),
            "stable_safe_successes": sum(r["physical"]["success"] for r in rows),
            "success_disagreement_trials": sum(r["source"]["success"] != r["physical"]["success"]
                                                for r in rows),
        }
        result[key] = item
        lines.append(f'{name} & {item["source_events"]} & {item["stable_events"]} & '
                     f'{item["source_safe_successes"]} & {item["stable_safe_successes"]}')
    tex_table("evaluator_audit_table.tex", "Evaluator-only audit of the same 800 fixed routes per method",
              "tab:evaluator", "lrrrr",
              r"Method & \multicolumn{2}{c}{Total events} & \multicolumn{2}{c}{Safe goals}\\"
              "\n" + r" & Index & Identity & Index & Identity", lines,
              note="Index: released evaluator matches changing list indices. Identity: stable human matching. "
                   "Routes and executions are identical; these differences measure evaluation accounting, not a planner intervention.")
    return result


def repair_audit():
    trials, raw = load_jsonl("repair_audit_trials.jsonl")
    manifest = load_json("repair_audit_manifest.json")
    assert manifest["complete"]
    assert hashlib.sha256(raw).hexdigest() == manifest["raw_sha256"]
    summary = load_json("repair_audit_summary.json")
    assert len(trials) == summary["pairs"]
    assert len({(r["configuration"], r["seed"]) for r in trials}) == len(trials)
    for variant in ("released", "repaired"):
        for key in ("raw_candidates", "valid_candidates", "invalid_candidates", "action_alignment_errors"):
            assert sum(r["variants"][variant][key] for r in trials) == summary["variants"][variant][key]
    assert sum(r["scoring"]["source_vs_stable_path_changed"] for r in trials) == summary["scoring"]["source_vs_stable_path_changes"]
    assert abs(st.mean(r["scoring"]["excess_empirical_events"] for r in trials)
               - summary["scoring"]["mean_excess_empirical_events"]) < 1e-12
    lines = []
    for config, item in summary["by_configuration"].items():
        side = config.split("_")[1].split("x")[0]
        scoring = item["scoring"]
        lines.append(f'{side} & {item["pairs"]} & '
                     f'{item["variants"]["released"]["valid_candidates"]} & '
                     f'{item["variants"]["repaired"]["valid_candidates"]} & '
                     f'{scoring["source_vs_stable_path_changes"]} & '
                     f'{scoring["mean_excess_empirical_events"]:.5f}')
    tex_table("repair_audit_table.tex", "Paired generator and fixed-candidate score audit",
              "tab:repair", "rrrrrr", r"Side & Pairs & Released & Repaired & Changed & $\Delta\hat C$", lines,
              note="Released/Repaired: valid candidates over ten paired seeds, with identical trained Q tables and initial generator RNG. "
                   "Changed: source-score versus stable-event-score route changes on the same repaired pool. "
                   r"$\Delta\hat C$: mean excess empirical events of the source-score choice; not a held-out execution effect.")
    return summary


def study_artifacts():
    rows, raw = load_jsonl("revision_study_trials.jsonl.gz")
    manifest = load_json("revision_study_manifest.json")
    summary = load_json("revision_study_summary.json")
    assert manifest["status"] == "complete"
    assert hashlib.sha256(raw).hexdigest() == manifest["raw_records"]["uncompressed_sha256"]
    assert hashlib.sha256((DATA / "revision_study_trials.jsonl.gz").read_bytes()).hexdigest() == manifest["raw_records"]["compressed_sha256"]
    assert len(rows) == manifest["planning_records"] == summary["all"]["planning_records"]
    assert len({r["cluster"] for r in rows}) == manifest["independent_scene_clusters"]
    assert len({(r["cluster"], r["slack"], r["scenarios"]) for r in rows}) == len(rows)
    expected = set(product(manifest["families"], manifest["sides"], manifest["densities"],
                           range(manifest["rounds"]), manifest["slacks"], manifest["forecast_budgets"]))
    assert {(r["family"], r["side"], r["density"], r["trial"], r["slack"], r["scenarios"])
            for r in rows} == expected
    archive = manifest.get("measured_runner_archive")
    if archive:
        assert hashlib.sha256((DATA / archive["filename"]).read_bytes()).hexdigest() == archive["sha256"]
        assert archive["sha256"] == manifest["source_hashes"]["comparison_workflow/revision_study.py"]
    memory_profile = manifest.get("memory_profiling")
    if memory_profile:
        assert memory_profile["status"] == "complete" and memory_profile["forecast_replay_hashes_verified"]
        assert hashlib.sha256((HERE.parent / "comparison_workflow/revision_study.py").read_bytes()).hexdigest() == memory_profile["source_sha256"]
    for row in rows:
        assert row["exact_agreement"]
        dp, graph = (row["methods"][m] for m in ("dp", "dijkstra"))
        assert (dp["forecast_total_conflicts"], len(dp["path"])) == (graph["forecast_total_conflicts"], len(graph["path"]))
        pool, raw_pool, source = (row["methods"][m]["forecast_total_conflicts"]
                                  for m in ("pool_count", "unfiltered_count", "mprl_reset"))
        if pool is not None:
            assert dp["forecast_total_conflicts"] <= raw_pool <= pool <= source
        for condition, outcomes in row["outcomes"].items():
            for method, result in outcomes.items():
                counts = result["execution_event_counts"]
                assert len(counts) == manifest["execution_scenarios"]
                assert abs(st.mean(counts) - result["events"]) < 1e-12
                expected_success = st.mean(c == 0 for c in counts) if result["completion"] else 0.
                assert abs(expected_success - result["collision_free_success"]) < 1e-12
    for group, item in summary.items():
        if group in ("revisits", "elapsed_seconds"):
            continue
        if group == "all":
            subset = rows
        else:
            key, value = group.split("=", 1)
            subset = [r for r in rows if str(r[key]) == value]
        assert len(subset) == item["planning_records"]
        for condition in ("0.1", "0.2", "joint_pause"):
            for method in METHODS:
                for endpoint in ("completion", "collision_free_success", "events"):
                    actual = st.mean(r["outcomes"][condition][method][endpoint] for r in subset)
                    assert abs(actual - item["factors"][condition]["methods"][method][endpoint]) < 1e-12
        for method in METHODS:
            for raw_key, summary_key in (("planning_seconds", "mean_forecast_inclusive"),
                                         ("selection_seconds", "mean_selector")):
                assert abs(st.mean(r["methods"][method][raw_key] for r in subset)
                           - item["timing_seconds"][method][summary_key]) < 1e-12
    overall = summary["all"]
    columns = [best_values([overall["objectives"][m] for m in METHODS], ".4f"),
               best_values([100*overall["factors"]["0.1"]["methods"][m]["completion"]
                            for m in METHODS], ".2f", higher=True)]
    for condition in ("0.1", "0.2", "joint_pause"):
        columns += [best_values([100*overall["factors"][condition]["methods"][m]["collision_free_success"]
                                 for m in METHODS], ".2f", higher=True),
                    best_values([overall["factors"][condition]["methods"][m]["events"]
                                 for m in METHODS], ".4f")]
    lines = []
    for index, method in enumerate(METHODS):
        lines.append(" & ".join([NAMES[method], *(column[index] for column in columns)]))
    headings = (r"Method & $\hat C$ & Goal & \multicolumn{2}{c}{Matched} & "
                r"\multicolumn{2}{c}{Factor 0.2} & \multicolumn{2}{c}{Joint pauses}\\" + "\n"
                + r" & & (\%) & S (\%) & C & S (\%) & C & S (\%) & C")
    tex_table("revision_outcomes_table.tex", "Fully reset procedural-map study and mechanism ablations",
              "tab:reset", "lrrrrrrrr", headings, lines, wide=True,
              note=rf'{len(rows)} planning records from {overall["clusters"]} independent scene clusters. '
                   rf'Each route faces {manifest["execution_scenarios"]} paired futures per execution condition. '
                   r"$\hat C$: selected route's forecast mean event count (completed plans only); "
                   "S: collision-free goal success; C: mean execution events. All failures remain in outcome denominators. "
                   "Pool-count changes only the score on MPRL-reset's filtered candidates; Raw-pool-count also removes SIM filtering. "
                   "Exact solvers can choose different tied routes. Bold: highest success/completion and lowest event count, including ties.")
    lines = []
    labels = [(f"family={f}", f.title()) for f in manifest["families"]]
    labels += [(f"side={v}", f"Side {v}") for v in manifest["sides"]]
    labels += [(f"density={v}", rf"Density {100*v:g}\%") for v in manifest["densities"]]
    labels += [(f"slack={v}", f"Slack {v}") for v in manifest["slacks"]]
    labels += [(f"scenarios={v}", f"M={v}") for v in manifest["forecast_budgets"]]
    for key, label in labels:
        item = summary[key]
        matched = item["factors"]["0.1"]
        pair = matched["paired_success_dp_minus_mprl"]
        low, high = (100*v for v in pair["ci95"])
        values = best_values([100*matched["methods"][method]["collision_free_success"]
                              for method in ("dp", "mprl_reset")], ".2f", higher=True)
        lines.append(f'{label} & {item["planning_records"]} & {values[0]} & {values[1]} & '
                     f'{100*pair["difference"]:+.2f} [{low:+.2f}, {high:+.2f}]')
    tex_table("revision_sweep_table.tex", "Matched reset-world success by experimental factor",
              "tab:reset-sweeps", "lrrrr", r"Factor & Plans & DP (\%) & MPRL (\%) & Difference [95\% CI]", lines,
              note="Each row averages over the remaining factors; rows overlap and are not independent. "
                   "Intervals resample scene clusters within family/side/density strata, preserving all reused slack/budget conditions and futures. "
                   "MPRL denotes MPRL-reset; differences are percentage points. Bold marks the higher success in each row, including ties. No multiplicity adjustment.")
    lines = []
    memory = load_json("revision_study_memory.json")
    assert len(memory) == len(manifest["families"])*len(manifest["sides"])
    if memory_profile:
        assert len(memory) == memory_profile["cases"]
    exact_methods = ("dp", "dijkstra")
    selections = best_values([1000*overall["timing_seconds"][m]["mean_selector"]
                             for m in exact_methods], ".3f")
    totals = best_values([1000*overall["timing_seconds"][m]["mean_forecast_inclusive"]
                         for m in exact_methods], ".3f")
    peaks = {m: [r["measurements"][m]["peak_rss_kib"] / 1024 for r in memory]
             for m in exact_methods}
    lowest_peak = min(round(max(values), 2) for values in peaks.values())
    for index, method in enumerate(exact_methods):
        rss = f'{min(peaks[method]):.2f}--{max(peaks[method]):.2f}'
        if round(max(peaks[method]), 2) == lowest_peak:
            rss = rf'\textbf{{{rss}}}'
        lines.append(f'{NAMES[method]} & {selections[index]} & {totals[index]} & {rss}')
    tex_table("revision_exact_table.tex", "Matched exact implementations over the reset study",
              "tab:exact", "lrrr", r"Method & Select (ms) & Total (ms) & RSS (MiB)", lines,
              note="Selector includes independent event-cost construction, layout and search. Forecast-inclusive time adds fresh model setup, simulation and coordinate conversion. "
                   "Imports and native compilation are excluded. RSS is the absolute VmHWM range across six fresh selection-worker cases (inputs included; forecasting workspace excluded). "
                   "Python Dijkstra versus native C++ DP is an implementation comparison. Bold marks lower time and lower maximum RSS, including ties.")
    macros = dict(
        RevisionPlans=str(len(rows)), RevisionClusters=str(overall["clusters"]),
        RevisionScoreChanges=str(overall["score_choice_changes"]),
        RevisionCoverageImprovements=str(overall["strict_pool_objective_improvements"]),
        RevisionRevisitPlans=str(overall["dp_revisit_records"]),
        RevisionCandidateFailures=str(overall["candidate_failure_records"]),
        RevisionRevisitTrials=str(summary["revisits"]["trials"]),
        RevisionRevisitImprovements=str(summary["revisits"]["strict_improvements"]),
        RevisionRevisitReduction=f'{summary["revisits"]["mean_count_reduction"]:.4f}',
        RevisionMinHumans=str(min(r["humans"] for r in rows)),
        RevisionMaxHumans=str(max(r["humans"] for r in rows)))
    for condition, prefix in (("0.1", "Reset"), ("0.2", "Mismatch"), ("joint_pause", "Pause")):
        item = overall["factors"][condition]
        pair = item["paired_success_dp_minus_mprl"]
        macros[prefix+"DP"] = f'{100*item["methods"]["dp"]["collision_free_success"]:.2f}\\%'
        macros[prefix+"MPRL"] = f'{100*item["methods"]["mprl_reset"]["collision_free_success"]:.2f}\\%'
        macros[prefix+"Gain"] = f'{100*pair["difference"]:+.2f}'
        macros[prefix+"CI"] = f'[{100*pair["ci95"][0]:+.2f}, {100*pair["ci95"][1]:+.2f}]'
    (GEN / "revision_numbers.tex").write_text("% Generated; run generate_revision_artifacts.py.\n" +
        "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
    return summary, rows


def scaling_artifacts():
    payload = load_json("revision_scaling.json")
    manifest, rows = payload["manifest"], payload["records"]
    assert len(rows) == manifest["method_runs"] == 2*manifest["conditions"]
    groups = {}
    for row in rows:
        groups.setdefault((row["family"], row["side"], row["slack"], row["scenarios"]), {})[row["method"]] = row
    assert len(groups) == manifest["conditions"]
    assert set(groups) == set(product(manifest["families"], manifest["sides"],
                                      manifest["slacks"], manifest["scenarios"]))
    for filename, expected_hash in manifest["source_sha256"].items():
        assert hashlib.sha256((HERE.parent / filename).read_bytes()).hexdigest() == expected_hash
    for pair in groups.values():
        a, b = pair["dp"], pair["dijkstra"]
        for key in ("forecast_total_conflicts", "steps", "forecast_sha256", "geometry_sha256", "humans"):
            assert a[key] == b[key]
        for row in pair.values():
            assert row["steps"] == len(row["path"])-1
            assert row["peak_process_rss_mib"] >= row["baseline_peak_rss_mib"]
    lines, aggregate = [], []
    maximum_budget = max(manifest["scenarios"])
    for side in manifest["sides"]:
        for slack in manifest["slacks"]:
            pair = {m: [r for r in rows if r["side"] == side and r["slack"] == slack
                        and r["scenarios"] == maximum_budget and r["method"] == m]
                    for m in ("dp", "dijkstra")}
            dp, graph = pair["dp"], pair["dijkstra"]
            item = dict(side=side, slack=slack,
                        humans=[min(r["humans"] for r in dp), max(r["humans"] for r in dp)],
                        dp_states=st.mean(r["retained_states"] for r in dp),
                        dijkstra_expanded=st.mean(r["expanded_states"] for r in graph),
                        dp_seconds=st.mean(r["pipeline_seconds"] for r in dp),
                        dijkstra_seconds=st.mean(r["pipeline_seconds"] for r in graph),
                        dp_peak_mib=max(r["peak_process_rss_mib"] for r in dp),
                        dijkstra_peak_mib=max(r["peak_process_rss_mib"] for r in graph))
            aggregate.append(item)
            times = best_values([item["dp_seconds"], item["dijkstra_seconds"]], ".3f")
            peaks = best_values([item["dp_peak_mib"], item["dijkstra_peak_mib"]], ".1f")
            lines.append(f'{side} & {slack} & {item["humans"][0]}--{item["humans"][1]} & '
                         f'{item["dp_states"]:.0f} & {item["dijkstra_expanded"]:.0f} & '
                         f'{times[0]} & {times[1]} & {peaks[0]} & {peaks[1]}')
    tex_table("revision_scaling_table.tex", rf'Independent-map computational stress study ($M={maximum_budget}$)',
              "tab:revision-scaling", "rrrrrrrrr",
              r"Side & Slack & $K$ & $L_{\rm DP}$ & Expanded & \multicolumn{2}{c}{Pipeline (s)} & \multicolumn{2}{c}{Peak RSS (MiB)}\\"
              + "\n" + r" & & & & Dijkstra & DP & Dijkstra & DP & Dijkstra", lines, wide=True,
              note="States and times are means over three independently generated families (random obstacles, rooms, warehouse); RSS is the maximum over those three cases. "
                   r"$L_{\rm DP}$ counts feasible layout nodes, whereas Expanded counts popped Dijkstra labels. "
                   "Pipeline time is measured directly from model construction through selection in a fresh process; RSS is the absolute process high-water, including interpreter and native allocations. "
                   "One layout per family/side, no inferential interval. The complete 54-condition study also includes M=64. Cleared perimeter and boundary endpoints permit perimeter routes. Bold marks lower paired pipeline time and peak RSS, including ties.")
    return {"manifest": manifest, "aggregate_at_maximum_budget": aggregate}


def map_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))
    for ax, family in zip(axes, ("rooms", "slalom", "blocks")):
        # Predetermined first seed, larger side/density/slack/budget: no outcome selection.
        row = next(r for r in rows if r["family"] == family and r["side"] == 18
                   and r["density"] == .06 and r["trial"] == 0
                   and r["slack"] == 8 and r["scenarios"] == 256)
        problem, side = row["problem"], row["side"]
        grid = np.zeros((side, side))
        for x, y in problem["obstacles"]:
            grid[y, x] = 1
        ax.imshow(grid, origin="lower", cmap=ListedColormap(["#fafafa", "#575757"]),
                  extent=(-.5, side-.5, -.5, side-.5), interpolation="nearest")
        humans = np.asarray(problem["human_starts"])
        ax.scatter(humans[:, 0], humans[:, 1], s=10, c="#888888", marker="o", label="Human starts", zorder=3)
        for method, color, style in (("mprl_reset", "#D55E00", "--"), ("dp", "#0072B2", "-")):
            path = row["methods"][method]["path"]
            if path:
                path = np.asarray(path)
                ax.plot(path[:, 0], path[:, 1], style, color=color, lw=1.4, label=NAMES[method], zorder=4)
        for key, marker, color in (("start", "s", "#009E73"), ("goal", "*", "#CC79A7")):
            x, y = problem[key]
            ax.scatter(x, y, marker=marker, color=color, s=38, label=key.title(), zorder=5)
        ax.set_title(f'{family.title()}, K={row["humans"]}', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, .12, 1, 1), w_pad=.5)
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/revision_maps.pdf", bbox_inches="tight")
    fig.savefig(HERE / "figures/revision_maps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    GEN.mkdir(exist_ok=True)
    summary, rows = study_artifacts()
    output = {"evaluator_audit": evaluator_audit(), "repair_audit": repair_audit(),
              "reset_study": summary, "scaling": scaling_artifacts()}
    map_figure(rows)
    output["input_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(DATA.iterdir())
        if p.is_file() and (p.name.startswith(("revision_", "repair_audit"))
                            or p.name == "paper_repaired_trials.jsonl.gz")
    }
    (GEN / "revision_analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"evaluator_audit": output["evaluator_audit"],
                      "repair_pairs": output["repair_audit"]["pairs"]}, indent=2))


if __name__ == "__main__":
    main()
