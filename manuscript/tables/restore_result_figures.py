#!/usr/bin/env python3
"""Restore result figures from retained TeX summaries, without new evaluations.

Only the repaired MPRL implementation's retained benchmark values are plotted,
under the single display name MPRL. Sensitivity estimates and confidence limits
are read verbatim from the existing reset-study macros; this script performs no
simulation, outcome recomputation, or bootstrap resampling.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MANUSCRIPT = Path(__file__).resolve().parents[1]
BENCHMARK = MANUSCRIPT / "generated" / "main_table.tex"
RESET = MANUSCRIPT / "generated" / "revision_numbers.tex"
FIGURES = MANUSCRIPT / "figures"
BLUE = "#0072B2"
ORANGE = "#D55E00"


def benchmark_series() -> tuple[list[int], list[float], list[float], list[float], list[float]]:
    """Read the DP and repaired-MPRL columns, retaining their stored precision."""
    text = BENCHMARK.read_text()
    assert r"\multicolumn{2}{c}{DP}" in text
    assert r"\multicolumn{2}{c}{MPRL-R}" in text
    records = []
    for line in text.splitlines():
        if not line.startswith(r"$40\times40$ & "):
            continue
        cells = [cell.strip() for cell in line.removesuffix(r"\\").split("&")]
        assert len(cells) == 13
        if cells[1] not in {"2", "4", "6", "8", "10"}:
            continue
        records.append((int(cells[1]), float(cells[3]), float(cells[4]),
                        float(cells[11]), float(cells[12])))
    records.sort()
    assert [record[0] for record in records] == [2, 4, 6, 8, 10]
    return tuple(list(values) for values in zip(*records))


def sensitivity_estimates() -> tuple[list[float], list[float], list[float]]:
    text = RESET.read_text()

    def macro(name: str) -> list[float]:
        match = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]+)\}", text)
        assert match is not None, name
        return [float(value) for value in re.findall(r"[+-]?\d+(?:\.\d+)?", match[1])]

    means, lower, upper = [], [], []
    for prefix in ("Reset", "Mismatch", "Pause"):
        mean, = macro(prefix + "Gain")
        lo, hi = macro(prefix + "CI")
        assert lo <= mean <= hi
        means.append(mean)
        lower.append(lo)
        upper.append(hi)
    return means, lower, upper


def metadata(title: str, inputs: tuple[Path, ...]) -> dict[str, str | None]:
    provenance = {str(path.relative_to(MANUSCRIPT)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in inputs}
    return {"Title": title,
            "Creator": "restore_result_figures.py (retained TeX summaries)",
            "Subject": json.dumps(provenance, sort_keys=True),
            "CreationDate": None,
            "ModDate": None}


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8.2,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.4,
        "axes.linewidth": 0.55,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def crowded_navigation() -> None:
    humans, dp_success, dp_events, mprl_success, mprl_events = benchmark_series()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.20, top=0.78, wspace=0.38)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.84", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set_xticks(humans)
        ax.set_xlim(1.6, 11.85)
        ax.set_xlabel(r"Humans, $K$")

    for ax, dp, mprl in zip(axes, (dp_success, dp_events), (mprl_success, mprl_events)):
        ax.plot(humans, dp, color=BLUE, marker="o", markersize=3.6,
                linewidth=1.7, label="DP")
        ax.plot(humans, mprl, color=ORANGE, marker="s", markersize=3.6,
                markerfacecolor="white", markeredgewidth=0.8,
                linewidth=1.4, label="MPRL")

    axes[0].set_title("(a) Collision-free goal success", pad=8)
    axes[0].set_ylabel("Success (%)")
    axes[0].set_ylim(50, 102)
    axes[0].set_yticks([50, 60, 70, 80, 90, 100])
    axes[0].text(10.0, dp_success[-1] + 3.4, f"{dp_success[-1]:.0f}%",
                 color=BLUE, ha="center", fontsize=8)
    axes[0].text(10.0, mprl_success[-1] - 6.3, f"{mprl_success[-1]:.0f}%",
                 color=ORANGE, ha="center", fontsize=8)
    axes[0].plot([10.45, 10.45], [mprl_success[-1], dp_success[-1]], color=BLUE, linewidth=0.9)
    for value in (mprl_success[-1], dp_success[-1]):
        axes[0].plot([10.32, 10.58], [value, value], color=BLUE, linewidth=0.9)
    axes[0].text(10.60, (mprl_success[-1] + dp_success[-1]) / 2,
                 f"+{dp_success[-1] - mprl_success[-1]:.0f} pp", va="center",
                 color=BLUE, fontweight="bold", fontsize=8)

    axes[1].set_title("(b) Mean collision events", pad=8)
    axes[1].set_ylabel("Collision events / trial")
    axes[1].set_ylim(0, 0.62)
    axes[1].set_yticks([0, 0.2, 0.4, 0.6])
    for values, color in ((dp_events, BLUE), (mprl_events, ORANGE)):
        axes[1].text(10.35, values[-1] + 0.005, f"{values[-1]:.2f}", color=color,
                     va="center", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=2, frameon=False, columnspacing=2.5, handlelength=2.1)
    fig.savefig(FIGURES / "crowded_navigation.pdf",
                metadata=metadata("Crowded benchmark: DP and MPRL", (BENCHMARK,)))
    plt.close(fig)


def coverage_sensitivity() -> None:
    means, lower, upper = sensitivity_estimates()
    positions = [2, 1, 0]
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    fig.subplots_adjust(left=0.365, right=0.965, bottom=0.235, top=0.80)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="0.84", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.axvline(0, color="0.45", linewidth=0.6)
    errors = [[mean - lo for mean, lo in zip(means, lower)],
              [hi - mean for mean, hi in zip(means, upper)]]
    ax.errorbar(means, positions, xerr=errors, fmt="o", color=BLUE,
                markersize=4, linewidth=1.0, capsize=3.0, capthick=0.7)
    for mean, position in zip(means, positions):
        ax.text(mean, position + 0.21, f"+{mean:.2f}", color=BLUE,
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_yticks(positions, ["Matched motion", "Motion mismatch", "Joint pauses"])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_ylim(-0.5, 2.65)
    ax.set_xlim(-0.85, 17)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("Success gain (percentage points)")
    ax.set_title("DP success gain over MPRL", fontweight="bold", pad=10)
    fig.savefig(FIGURES / "coverage_sensitivity.pdf",
                metadata=metadata("Reset-study prediction sensitivity", (RESET,)))
    plt.close(fig)


if __name__ == "__main__":
    style()
    crowded_navigation()
    coverage_sensitivity()
    print("Restored navigation and sensitivity figures from retained TeX summaries.")
    print("Navigation series (K, DP success/events, MPRL success/events):", benchmark_series())
    print("Sensitivity (means, lower limits, upper limits):", sensitivity_estimates())
