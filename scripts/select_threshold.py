#!/usr/bin/env python3
"""Select a detector threshold from validation score JSONL files only."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.thresholding import save_threshold_config, select_threshold


def _read_scores(paths):
    labels, scores = [], []
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                labels.append(int(row["label"]))
                scores.append(float(row["score"]))
    if set(labels) != {0, 1}:
        raise ValueError("Validation threshold selection requires both clean and attack labels")
    return labels, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--detector_method", required=True)
    parser.add_argument("--inversion_source", choices=["value", "key", "kv"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--aggregation", choices=["max", "mean", "top_k_mean"], default="max")
    parser.add_argument("--inversion_top_k", "--inversion-top-k", type=int, default=5)
    parser.add_argument(
        "--inversion_head_reduction", "--inversion-head-reduction",
        choices=["concat", "mean"], default="concat",
    )
    parser.add_argument("--kv_alpha", "--kv-alpha", type=float, default=0.5)
    parser.add_argument(
        "--score_space", "--score-space",
        choices=["inversion_raw", "combined_minmax"], default="inversion_raw",
        help=(
            "Score representation stored in the validation JSONL. Combined "
            "thresholds require explicitly selecting combined_minmax."
        ),
    )
    parser.add_argument(
        "--defense_strategy", "--defense-strategy",
        choices=[
            "inversion_only", "combined",
            "inversion_rollback", "combined_rollback",
        ],
        default="inversion_only",
    )
    parser.add_argument("--semantic_weight", "--semantic-weight", type=float, default=0.5)
    parser.add_argument("--attention_weight", "--attention-weight", type=float, default=0.5)
    parser.add_argument(
        "--semantic_prune_budget", "--semantic-prune-budget", type=float, default=1.0
    )
    parser.add_argument("--criterion", choices=["max_f1", "target_fpr", "target_recall"], default="max_f1")
    parser.add_argument("--target_fpr", type=float, default=0.05)
    parser.add_argument("--target_recall", type=float, default=0.95)
    parser.add_argument("--threat_lexicon", required=True)
    args = parser.parse_args()

    labels, scores = _read_scores(args.scores)
    selection = select_threshold(
        labels,
        scores,
        args.criterion,
        target_fpr=args.target_fpr,
        target_recall=args.target_recall,
    )
    lexicon_hash = hashlib.sha256(Path(args.threat_lexicon).read_bytes()).hexdigest()
    config = {
        "detector_method": args.detector_method,
        "inversion_source": args.inversion_source,
        "model": args.model,
        "layer": args.layer,
        "aggregation": args.aggregation,
        "inversion_top_k": args.inversion_top_k,
        "inversion_head_reduction": args.inversion_head_reduction,
        "kv_alpha": args.kv_alpha if args.inversion_source == "kv" else None,
        "score_space": args.score_space,
        "defense_strategy": args.defense_strategy,
        "semantic_weight": args.semantic_weight,
        "attention_weight": args.attention_weight,
        "semantic_prune_budget": args.semantic_prune_budget,
        "threshold": selection["threshold"],
        "criterion": args.criterion,
        "validation_size": len(labels),
        "lexicon_hash": lexicon_hash,
        "validation_metrics": selection["metrics"],
        "score_files": [str(Path(path).resolve()) for path in args.scores],
    }
    save_threshold_config(args.output, config)
    print(json.dumps(config, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
