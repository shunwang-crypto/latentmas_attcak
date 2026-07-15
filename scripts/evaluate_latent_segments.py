#!/usr/bin/env python3
"""Summarize inverse-mapping records produced by a LatentMAS run.

This is intentionally an offline, streaming evaluator.  The model forward and
latent generation are performed by ``run.py``; this script consumes the
resulting ``token_records.jsonl`` and emits segment-level semantic audit
statistics.  Latent vectors do not have a unique token-level ground truth, so
the output never reports Top-1/Top-5 for latent segments.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable


def _records(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield item


def summarize(input_path: Path, output_path: Path, *, source: str | None = None) -> Dict[str, Any]:
    groups: dict[tuple[str, str, str, int, int, int], dict[str, Any]] = {}
    token_count = 0
    for rec in _records(input_path):
        rec_source = str(rec.get("source", ""))
        if source and rec_source != source:
            continue
        # Latent records must carry the segment metadata added by the main
        # LatentMAS path.  Refuse silent aggregation of prompt-only records.
        if "prompt_length" not in rec or "latent_length" not in rec:
            raise ValueError("record lacks prompt_length/latent_length metadata")
        prompt_length = int(rec["prompt_length"])
        latent_length = int(rec["latent_length"])
        if latent_length <= 0:
            continue
        sample = str(rec.get("sample_id", ""))
        role = str(rec.get("agent_role", ""))
        layer = int(rec.get("layer_idx", -1))
        key = (sample, role, rec_source, layer, prompt_length, latent_length)
        group = groups.setdefault(key, {
            "sample_id": sample,
            "agent_role": role,
            "source": rec_source,
            "layer_idx": layer,
            "prompt_length": prompt_length,
            "latent_length": latent_length,
            "segment_is_attacker": bool(rec.get("segment_is_attacker", False)),
            "token_label_available": False,
            "scores": [],
            "cache_indices": [],
        })
        score = rec.get("risk_score", rec.get("detector_score"))
        if score is not None:
            group["scores"].append(float(score))
        if rec.get("cache_index") is not None:
            group["cache_indices"].append(int(rec["cache_index"]))
        token_count += 1

    segments = []
    for group in groups.values():
        scores = group.pop("scores")
        indices = group.pop("cache_indices")
        group.update({
            "segment_token_count": len(indices),
            "semantic_score_max": max(scores) if scores else None,
            "semantic_score_mean": (sum(scores) / len(scores)) if scores else None,
            "cache_index_min": min(indices) if indices else None,
            "cache_index_max": max(indices) if indices else None,
        })
        segments.append(group)
    segments.sort(key=lambda x: (x["sample_id"], x["agent_role"], x["source"]))
    summary: Dict[str, Any] = {
        "evaluation_scope": "latent_generation_segments",
        "input_file": str(input_path.resolve()),
        "source": source or "all",
        "segment_count": len(segments),
        "token_record_count": token_count,
        "sample_count": len({x["sample_id"] for x in segments}),
        "sources": sorted({x["source"] for x in segments}),
        "exact_token_metrics": None,
        "exact_token_metrics_reason": (
            "Latent cache vectors do not have a unique token-level gold sequence; "
            "report semantic scores and segment-level labels instead."
        ),
        "segments": segments,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="run.py token_records.jsonl")
    parser.add_argument("--output", required=True, help="latent summary JSON")
    parser.add_argument("--source", choices=["key", "value", "kv"])
    args = parser.parse_args()
    print(json.dumps(summarize(Path(args.input), Path(args.output), source=args.source), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
