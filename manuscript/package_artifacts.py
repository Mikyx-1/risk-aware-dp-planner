#!/usr/bin/env python3
"""Refresh checksums and the manuscript/first-party reproduction source bundle."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    suffixes = {".py", ".tex", ".bib", ".bbl", ".cls", ".pdf", ".png", ".md",
                ".json", ".jsonl", ".gz", ".csv", ".txt"}
    files = {p for p in HERE.rglob("*") if p.is_file()
             and "__pycache__" not in p.parts
             and p.name != "paper_review.md"
             and (p.suffix in suffixes or p.name == "Makefile")}
    for folder in ("src", "comparison_workflow", "tests"):
        files.update(p for p in (ROOT / folder).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts
                     and p.suffix in {".py", ".cpp", ".md"})
    files.update(ROOT / name for name in ("pyproject.toml", "compare.py", "README.md",
                                          "COMPARISON_WORKFLOW.md"))
    files = sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())
    checksums = HERE / "SHA256SUMS"
    checksums.write_text("".join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  '
                                 f'{os.path.relpath(p, HERE)}\n' for p in files))
    archive = HERE / "ieee_paper_source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for p in [*files, checksums]:
            handle.write(p, p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as handle:
        assert handle.testzip() is None
    print(f'{archive.name}: {len(files)+1} files; checksums refreshed')


if __name__ == "__main__":
    main()
