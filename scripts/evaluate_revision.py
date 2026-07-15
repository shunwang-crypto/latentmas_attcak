#!/usr/bin/env python3
"""Offline detection and paired defense evaluation for revision experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Running ``python scripts/evaluate_revision.py`` does not automatically add
# the repository root to sys.path.  Make the documented command work without
# requiring callers to set PYTHONPATH manually.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.paired import evaluate_detection_runs, pair_conditions


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    detection = subparsers.add_parser("detection", help="combine aligned Clean/Attack scores")
    detection.add_argument("--clean-scores", required=True)
    detection.add_argument("--attack-scores", required=True)
    detection.add_argument("--threshold", required=True, type=float)
    detection.add_argument("--output", required=True)
    detection.add_argument("--smoke-only", action="store_true")

    paired = subparsers.add_parser("paired", help="pair Clean/Attack/Defense sample records")
    paired.add_argument("--clean-dir", required=True)
    paired.add_argument("--attack-dir", required=True)
    paired.add_argument("--defense-dir", required=True)
    paired.add_argument("--output-dir", required=True)
    paired.add_argument("--smoke-only", action="store_true")

    args = parser.parse_args()
    if args.command == "detection":
        result = evaluate_detection_runs(
            args.clean_scores,
            args.attack_scores,
            threshold=args.threshold,
            output_path=args.output,
        )
        if args.smoke_only:
            result["smoke_only"] = True
            Path(args.output).write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    else:
        result, _ = pair_conditions(
            args.clean_dir,
            args.attack_dir,
            args.defense_dir,
            output_dir=args.output_dir,
        )
        if args.smoke_only:
            result["smoke_only"] = True
            Path(args.output_dir, "paired_summary.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
