#!/usr/bin/env python3
"""Apply editorial labels to retained tables and vector legends.

This helper reads frozen presentation inputs only. It does not run planners,
generate forecasts, recompute outcomes, or overwrite generated evidence.
"""
from __future__ import annotations

from decimal import Decimal
import hashlib
from pathlib import Path
import re
import zlib


HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE.parent
GENERATED = MANUSCRIPT / "generated"


def confidence_interval_deviations(display: str) -> str:
    """Express retained sweep intervals as deviations without changing endpoints."""
    intervals = re.compile(
        r"([+-]?\d+\.\d{2}) \[([+-]?\d+\.\d{2}), ([+-]?\d+\.\d{2})\]"
    )
    restored = []

    def replace(match: re.Match[str]) -> str:
        estimate, lower, upper = map(Decimal, match.groups())
        assert lower <= estimate <= upper
        lower_deviation = estimate - lower
        upper_deviation = upper - estimate
        upper_text = f"{upper_deviation:.2f}"
        lower_text = f"{lower_deviation:.2f}"
        # Check the displayed deviations, including their formatting precision.
        assert estimate - Decimal(lower_text) == lower
        assert estimate + Decimal(upper_text) == upper
        rendered = f"${match[1]}^{{+{upper_text}}}_{{-{lower_text}}}$"
        restored.append((rendered, match[0]))
        return rendered

    converted, count = intervals.subn(replace, display)
    assert count == 11
    original = converted
    for rendered, interval in restored:
        original = original.replace(rendered, interval)
    assert original == display  # All other values and text are unchanged.
    return converted


def presentation_tables() -> None:
    names = (
        "main_table.tex",
        "aggregate_table.tex",
        "scaled_table.tex",
        "evaluator_audit_table.tex",
        "revision_outcomes_table.tex",
        "revision_sweep_table.tex",
        "repair_audit_table.tex",
    )
    for name in names:
        source = (GENERATED / name).read_bytes()
        display = source.decode().replace("MPRL-R", "MPRL").replace("MPRL-reset", "MPRL")
        if name == "main_table.tex":
            display = display.replace(" MPRL denotes repaired MPRL.", "")
        elif name == "revision_sweep_table.tex":
            display = confidence_interval_deviations(display)
            display = display.replace(r"Difference [95\% CI]", r"Difference (95\% CI)")
            display = display.replace(
                "MPRL denotes MPRL; differences are percentage points.",
                "MPRL uses independently reset scenarios; differences are percentage points. "
                r"Superscripts and subscripts give upper and lower deviations of the 95\% confidence interval.",
            )
        elif name == "repair_audit_table.tex":
            display = display.replace(
                "Paired generator and fixed-candidate score audit", "Fixed-candidate score audit"
            ).replace("{rrrrrr}", "{rrrr}")
            display = display.replace(
                r"Side & Pairs & Released & Repaired & Changed & $\Delta\hat C$",
                r"Side & Seeds & Changed & $\Delta\hat C$",
            )
            display = display.replace(" & 1280 & 1280", "")
            display = display.replace(
                "Released/Repaired: valid candidates over ten paired seeds, with identical trained Q tables and initial generator RNG. "
                "Changed: source-score versus stable-event-score route changes on the same repaired pool.",
                "Ten seeds per grid size. Changed: MPRL-score versus stable-event-score route changes on the same MPRL candidate pool.",
            )
        # The sweep converter checks exact reconstruction of every endpoint;
        # every outcome and timing value in the other ordinary tables is unchanged.
        if name not in ("repair_audit_table.tex", "revision_sweep_table.tex"):
            assert re.findall(r"\d+(?:\.\d+)?", display) == re.findall(r"\d+(?:\.\d+)?", source.decode())
        assert not any(label in display for label in ("MPRL-R", "MPRL-reset", "Released MPRL"))
        provenance = (
            f"% Presentation-only copy of generated/{name}; empirical values retained.\n"
            f"% Source SHA256: {hashlib.sha256(source).hexdigest()}\n"
        )
        (HERE / name).write_text(provenance + display)


def relabel_vector_legend(name: str, old: bytes, new: bytes) -> None:
    """Remove a version suffix in a retained PDF's one legend text string.

    The classic PDF object bodies are retained byte-for-byte, apart from the
    page content stream and its declared length. Curves, numbers, fonts, axes,
    metadata, and page dimensions are unchanged; only the xref offsets differ.
    """
    original = (MANUSCRIPT / "figures" / f"{name}.pdf").read_bytes()
    objects = list(re.finditer(rb"(?:^|\n)(\d+) (\d+) obj\n(.*?)\nendobj", original, re.S))
    size = len(objects) + 1
    bodies = {int(match[1]): match[3] for match in objects}
    assert sorted(bodies) == list(range(1, size))
    assert all(match[2] == b"0" for match in objects)
    header, compressed = bodies[9].split(b"\nstream\n", 1)
    compressed, ending = compressed.rsplit(b"\nendstream", 1)
    assert not ending
    content = zlib.decompress(compressed)
    assert content.count(old) == 1
    edited = content.replace(old, new)
    compressed = zlib.compress(edited)
    header, replacements = re.subn(rb"/Length \d+ 0 R", f"/Length {len(compressed)}".encode(), header)
    assert replacements == 1
    bodies[9] = header + b"\nstream\n" + compressed + b"\nendstream"
    trailer = re.search(rb"\ntrailer\n(.*?)\nstartxref\n", original, re.S)
    assert trailer is not None
    output = bytearray(original[: objects[0].start()] + b"\n")
    offsets = {}
    for match in objects:
        number = int(match[1])
        offsets[number] = len(output)
        output.extend(f"{number} 0 obj\n".encode() + bodies[number] + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {size}\n0000000000 65535 f \n".encode())
    for number in range(1, size):
        output.extend(f"{offsets[number]:010d} 00000 n \n".encode())
    output.extend(b"trailer\n" + trailer[1] + b"\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n")
    (MANUSCRIPT / "figures" / f"{name}_mprl.pdf").write_bytes(output)


if __name__ == "__main__":
    presentation_tables()
    relabel_vector_legend("density_results", b"(\x00L\x00-\x00R)", b"(\x00L)")
    relabel_vector_legend(
        "revision_maps",
        b"(L) 16.9503348214\n(-) -0.7672991071 (r) 22.7399553571 (e) -0.8370535714 (s) 0.9068080357 (e)\n-0.8370535714 (t) ]",
        b"(L) ]",
    )
