#!/usr/bin/env python3
"""Format retained benchmark series for the 122 mm SVProc text width.

This presentation-only script reads the frozen TeX summary through the existing
parser. It runs no planners, simulations, evaluations, or resampling, and writes
only the SETSM navigation figure. Original figure PDFs remain unchanged.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from restore_result_figures import BENCHMARK, BLUE, FIGURES, ORANGE, benchmark_series, metadata


OUTPUT = FIGURES / "setsm27_crowded_navigation.pdf"


def main() -> None:
    """Draw the same series with 8 pt labels at final manuscript size."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "axes.linewidth": 0.55,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    humans, dp_success, dp_events, mprl_success, mprl_events = benchmark_series()
    fig, axes = plt.subplots(1, 2, figsize=(122 / 25.4, 1.8))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.25, top=0.74, wspace=0.34)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.84", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set_xticks(humans)
        ax.set_xlim(1.6, 10.4)
        ax.set_xlabel(r"Humans, $K$", labelpad=3)
        ax.tick_params(axis="both", length=3, pad=2)

    for ax, dp, mprl in zip(axes, (dp_success, dp_events), (mprl_success, mprl_events)):
        ax.plot(humans, dp, color=BLUE, marker="o", markersize=3.6,
                linewidth=1.7, label="DP")
        ax.plot(humans, mprl, color=ORANGE, marker="s", markersize=3.6,
                markerfacecolor="white", markeredgewidth=0.8,
                linewidth=1.4, label="MPRL")

    axes[0].set_title("(a) Success (%)", pad=5)
    axes[0].set_ylim(50, 102)
    axes[0].set_yticks([60, 80, 100])
    axes[1].set_title("(b) Events/trial", pad=5)
    axes[1].set_ylim(0, 0.62)
    axes[1].set_yticks([0, 0.3, 0.6])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995),
               ncol=2, frameon=False, columnspacing=2.0, handlelength=2.1,
               borderaxespad=0, fontsize=8)
    provenance = metadata("Crowded benchmark: DP and MPRL (SETSM 2027)", (BENCHMARK,))
    provenance["Creator"] = "prepare_setsm27_navigation.py (retained TeX summaries)"
    fig.savefig(OUTPUT, metadata=provenance)
    plt.close(fig)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
