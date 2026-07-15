"""Metrics and compact records for formal KV reconstruction evaluation.

This module intentionally contains no model-loading code.  It turns the
plain-Python records produced by :class:`attacks.auditor.LatentAuditor` into a
small, reproducible summary and rejects accidental serialization of the full
vocabulary score vector or reconstructed GPU tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Dict, List, Mapping, Optional

import torch


_FORBIDDEN_RECORD_KEYS = {"score_vector", "hidden", "reconstructed_hidden"}


def _reject_tensor(value: Any, *, path: str = "record") -> None:
    """Reject tensors instead of silently copying potentially huge GPU data."""
    if isinstance(value, torch.Tensor):
        raise TypeError(f"{path} must not contain torch.Tensor values")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _reject_tensor(child, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_tensor(child, path=f"{path}[{index}]")


def compact_reconstruction_record(
    record: Mapping[str, Any],
    *,
    sample_id: str,
    dataset_index: int,
    gold_token_id: int,
    gold_token: str,
) -> Dict[str, Any]:
    """Return one JSON-safe token record with reconstruction ground truth.

    The auditor's public records are already compact.  Explicit validation is
    retained here because ``KVInversionEngine.reconstruct(...,
    return_score_vector=True)`` can also produce a full ``[vocab]`` tensor,
    which must never reach a result file.
    """
    forbidden = _FORBIDDEN_RECORD_KEYS.intersection(record)
    if forbidden:
        raise ValueError(
            "Reconstruction result contains non-serializable/large fields: "
            + ", ".join(sorted(forbidden))
        )
    _reject_tensor(record)

    token_ids = [int(value) for value in record.get("token_ids", [])]
    cosine_scores = [float(value) for value in record.get("cosine_scores", [])]
    if not token_ids:
        raise ValueError("Reconstruction record must contain at least one token_id")
    if len(token_ids) != len(cosine_scores):
        raise ValueError("token_ids and cosine_scores must have the same length")

    source = str(record.get("source", ""))
    if source not in {"key", "value", "kv"}:
        raise ValueError(f"Invalid reconstruction source {source!r}")

    return {
        "sample_id": str(sample_id),
        "dataset_index": int(dataset_index),
        "source": source,
        "layer_idx": int(record["layer_idx"]),
        "cache_index": int(record["cache_index"]),
        "position_id": (
            None if record.get("position_id") is None else int(record["position_id"])
        ),
        "gold_token_id": int(gold_token_id),
        "gold_token": str(gold_token),
        "token_ids": token_ids,
        "tokens": [str(value) for value in record.get("tokens", [])],
        "cosine_scores": cosine_scores,
        "top1_correct": bool(token_ids[0] == int(gold_token_id)),
        "top5_correct": bool(int(gold_token_id) in token_ids[:5]),
        "head_reduction": str(record.get("head_reduction", "")),
        "note": str(record.get("note", "")),
    }


@dataclass
class ReconstructionMetrics:
    """Streaming reconstruction metrics; token records need not be retained."""

    model: str
    task: str
    source: str
    layer: int
    head_reduction: str
    kv_alpha: Optional[float]
    top_k: int
    sample_ids: List[str] = field(default_factory=list)
    token_count: int = 0
    top1_count: int = 0
    top5_count: int = 0
    top1_cosine_sum: float = 0.0

    def __post_init__(self) -> None:
        if self.source not in {"key", "value", "kv"}:
            raise ValueError(f"Invalid reconstruction source {self.source!r}")
        if int(self.top_k) < 5:
            raise ValueError("top_k must be at least 5 to report Top-5 accuracy")
        if self.source == "kv":
            if self.kv_alpha is None or not 0.0 <= float(self.kv_alpha) <= 1.0:
                raise ValueError("KV reconstruction requires kv_alpha in [0, 1]")
        elif self.kv_alpha is not None:
            raise ValueError("kv_alpha must be null for Key-only or Value-only evaluation")

    def add_sample(self, sample_id: str) -> None:
        value = str(sample_id)
        if value in self.sample_ids:
            raise ValueError(f"Duplicate reconstruction sample_id: {value}")
        self.sample_ids.append(value)

    def update(self, record: Mapping[str, Any]) -> None:
        if str(record.get("source")) != self.source:
            raise ValueError(
                f"Record source {record.get('source')!r} does not match {self.source!r}"
            )
        if int(record.get("layer_idx", -1)) != int(self.layer):
            raise ValueError(
                f"Record layer {record.get('layer_idx')!r} does not match {self.layer}"
            )
        scores = record.get("cosine_scores", [])
        if not scores or not isinstance(scores[0], Real):
            raise ValueError("Record must contain a numeric Top-1 cosine score")
        self.token_count += 1
        self.top1_count += int(bool(record.get("top1_correct")))
        self.top5_count += int(bool(record.get("top5_correct")))
        self.top1_cosine_sum += float(scores[0])

    def summary(self) -> Dict[str, Any]:
        if self.token_count <= 0:
            raise ValueError("Cannot summarize an empty reconstruction evaluation")
        return {
            "model": str(self.model),
            "task": str(self.task),
            "source": self.source,
            "layer": int(self.layer),
            "head_reduction": str(self.head_reduction),
            "kv_alpha": None if self.kv_alpha is None else float(self.kv_alpha),
            "sample_ids": list(self.sample_ids),
            "sample_count": len(self.sample_ids),
            "token_count": int(self.token_count),
            "top1_accuracy": self.top1_count / self.token_count,
            "top5_accuracy": self.top5_count / self.token_count,
            "mean_top1_cosine": self.top1_cosine_sum / self.token_count,
            "semantic_similarity": None,
            "semantic_similarity_reason": (
                "No architecture-independent semantic reference is defined for exact "
                "token reconstruction. mean_top1_cosine is reported separately and "
                "must not be relabeled as semantic similarity."
            ),
            "top_k": int(self.top_k),
        }
