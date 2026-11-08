#!/usr/bin/env python3
"""Verify recorded replay sources, then rebuild its validated tables and macros."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from released_comparison import DEFAULT, HERE, ROOT, digest, generate, output_path


def portable_source(recorded):
    """Resolve recorded checkout paths when the source package is relocated."""
    marker = '/risk-aware-dp-planner/'
    if marker in recorded:
        return ROOT / recorded.rsplit(marker, 1)[1]
    return Path(recorded)


def verify(prefix=DEFAULT):
    manifest = json.loads(output_path(prefix, '_manifest.json').read_text())
    archive = HERE / 'data/released_comparison_measured.py'
    live_runner = HERE / 'released_comparison.py'
    recorded_runner = next((sha for filename, sha in manifest['source_sha256'].items()
                            if filename.endswith('/manuscript/released_comparison.py')), None)
    measured = next((p for p in (live_runner, archive)
                     if p.is_file() and digest(p) == recorded_runner), None)
    if measured is None:
        raise AssertionError('Measured replay runner is missing or changed')
    checked = {}
    for filename, expected in manifest['source_sha256'].items():
        path = portable_source(filename)
        if path.name == 'released_comparison.py':
            path = measured
        if digest(path) != expected:
            raise AssertionError(f'Recorded replay source changed: {path}')
        checked[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = expected
    summary = generate(prefix)
    audit = dict(source_files_verified=len(checked), source_sha256=checked,
        measured_runner_sha256=digest(measured),
        generator_sha256=digest(HERE / 'released_comparison.py'),
        verifier_sha256=digest(__file__),
        paired_trials_verified=summary['trials'],
        original_method_outcomes_verified=summary['original_method_outcomes_verified'])
    (HERE / 'generated/released_provenance.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'Verified {len(checked)} recorded sources and {summary["trials"]} paired replay trials')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT, help='Evidence filename prefix')
    args = parser.parse_args()
    verify(args.output.resolve())


if __name__ == '__main__':
    main()
