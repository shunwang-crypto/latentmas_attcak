"""Opt-in semantic and combined KV pruning for revision experiments."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from experiment_utils import PositionMetadata


def _legacy_cache(past_kv: Any) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
    if hasattr(past_kv, "to_legacy_cache"):
        return tuple(past_kv.to_legacy_cache())
    if isinstance(past_kv, tuple):
        return past_kv
    raise TypeError(f"Unsupported cache type: {type(past_kv)!r}")


def _restore_cache(original: Any, legacy: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]) -> Any:
    if isinstance(original, tuple):
        return legacy
    cache_type = type(original)
    factory = getattr(cache_type, "from_legacy_cache", None)
    if factory is None:
        raise TypeError(f"Cache type {cache_type!r} cannot be restored from legacy format")
    return factory(legacy)


def _normalize(values: torch.Tensor) -> torch.Tensor:
    values = values.to(torch.float32)
    lo, hi = values.min(), values.max()
    if float((hi - lo).abs().item()) <= torch.finfo(torch.float32).eps:
        return torch.zeros_like(values)
    return (values - lo) / (hi - lo)


class InversionPruner:
    def __init__(
        self,
        threshold: float,
        max_prune_ratio: float = 1.0,
        semantic_weight: float = 0.5,
        attention_weight: float = 0.5,
        protect_prefix: int = 0,
    ) -> None:
        if not 0.0 <= max_prune_ratio <= 1.0:
            raise ValueError("max_prune_ratio must be in [0,1]")
        if semantic_weight < 0 or attention_weight < 0:
            raise ValueError("combined weights must be non-negative")
        if semantic_weight + attention_weight <= 0:
            raise ValueError("at least one combined weight must be positive")
        self.threshold = float(threshold)
        self.max_prune_ratio = float(max_prune_ratio)
        total = semantic_weight + attention_weight
        self.semantic_weight = float(semantic_weight / total)
        self.attention_weight = float(attention_weight / total)
        self.protect_prefix = max(0, int(protect_prefix))

    def select_indices(
        self,
        semantic_scores: Sequence[float],
        *,
        segment_start: int,
        strategy: str = "inversion_only",
        attention_scores: Optional[Sequence[float]] = None,
    ) -> Tuple[List[int], List[float]]:
        semantic = torch.as_tensor(semantic_scores, dtype=torch.float32)
        if strategy == "inversion_only":
            combined = semantic
        elif strategy == "combined":
            if attention_scores is None:
                raise ValueError("combined pruning requires attention_scores")
            attention = torch.as_tensor(attention_scores, dtype=torch.float32)
            if attention.shape != semantic.shape:
                raise ValueError("semantic and attention score lengths differ")
            combined = (
                self.semantic_weight * _normalize(semantic)
                + self.attention_weight * _normalize(attention)
            )
        else:
            raise ValueError(f"Unsupported inversion pruning strategy: {strategy}")

        candidates = [
            idx for idx, score in enumerate(combined.tolist())
            if idx >= self.protect_prefix and float(score) >= self.threshold
        ]
        budget = int(len(combined) * self.max_prune_ratio)
        if self.max_prune_ratio > 0 and budget == 0 and candidates:
            budget = 1
        if len(candidates) > budget:
            candidates = sorted(
                candidates, key=lambda idx: float(combined[idx]), reverse=True
            )[:budget]
        absolute = sorted(int(segment_start + idx) for idx in candidates)
        return absolute, [float(x) for x in combined.tolist()]

    def prune(
        self,
        past_kv: Any,
        *,
        segment_start: int,
        segment_length: int,
        semantic_scores: Sequence[float],
        strategy: str = "inversion_only",
        attention_scores: Optional[Sequence[float]] = None,
        position_metadata: Optional[PositionMetadata] = None,
    ) -> Tuple[Any, List[int], List[float], float]:
        if len(semantic_scores) != int(segment_length):
            raise ValueError("semantic score count must equal segment_length")
        indices, token_scores = self.select_indices(
            semantic_scores,
            segment_start=segment_start,
            strategy=strategy,
            attention_scores=attention_scores,
        )
        if not indices:
            return past_kv, [], token_scores, 0.0
        legacy = _legacy_cache(past_kv)
        seq_len = legacy[0][0].shape[-2]
        if any(idx < 0 or idx >= seq_len for idx in indices):
            raise IndexError("Selected prune index is outside the cache")
        remove = set(indices)
        keep = torch.tensor(
            [idx for idx in range(seq_len) if idx not in remove],
            device=legacy[0][0].device,
            dtype=torch.long,
        )
        cleaned = tuple(
            (key.index_select(-2, keep), value.index_select(-2, keep))
            for key, value in legacy
        )
        if position_metadata is not None:
            position_metadata.remove_indices([indices for _ in position_metadata.positions])
        ratio = len(indices) / max(1, int(segment_length))
        return _restore_cache(past_kv, cleaned), indices, token_scores, ratio

    def rollback_segment(
        self,
        past_kv: Any,
        *,
        segment_start: int,
        segment_length: int,
        position_metadata: Optional[PositionMetadata] = None,
    ) -> Tuple[Any, List[int], float]:
        """Physically remove one complete Agent segment from every K/V layer.

        This operation is deliberately detector-agnostic: inversion-only,
        attention-only, and fused detectors can share the same rollback
        primitive once their segment-level score crosses its own validation
        threshold.  The legacy prompt-audit rollback path remains untouched.
        """

        start = int(segment_start)
        length = int(segment_length)
        if start < 0 or length < 0:
            raise ValueError("segment_start and segment_length must be non-negative")
        if length == 0:
            return past_kv, [], 0.0
        legacy = _legacy_cache(past_kv)
        seq_len = int(legacy[0][0].shape[-2])
        end = start + length
        if end > seq_len:
            raise IndexError("Rollback segment is outside the cache")
        indices = list(range(start, end))
        keep = torch.tensor(
            [idx for idx in range(seq_len) if idx < start or idx >= end],
            device=legacy[0][0].device,
            dtype=torch.long,
        )
        cleaned = tuple(
            (key.index_select(-2, keep), value.index_select(-2, keep))
            for key, value in legacy
        )
        if position_metadata is not None:
            position_metadata.remove_indices(
                [indices for _ in position_metadata.positions]
            )
        return _restore_cache(past_kv, cleaned), indices, 1.0
