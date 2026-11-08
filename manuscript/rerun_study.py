#!/usr/bin/env python3
"""Rerun the recorded primary configuration and retain trials and tapes."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New study directory; existing directories are never overwritten")
    parser.add_argument("--baseline-source-dir", type=Path)
    args = parser.parse_args()
    from comparison_workflow.engine import run_study
    from comparison_workflow.csv_output import write_comparison_csv
    config = json.loads((HERE / "data/paper_repaired_manifest.json").read_text())["config"]
    config["baseline_cache"] = None
    config["baseline_source_dir"] = (str(args.baseline_source_dir.resolve())
                                     if args.baseline_source_dir else None)
    run_study(config, args.output)
    output = args.output.resolve()
    manifest = json.loads((output / "manifest.json").read_text())
    rows = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    write_comparison_csv(output / "configuration_results.csv", rows, manifest)
    print(f"Retained manifest, per-trial records, tapes and reports in {output}")


if __name__ == "__main__":
    main()
