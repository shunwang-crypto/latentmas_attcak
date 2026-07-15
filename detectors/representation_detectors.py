"""Non-generative cache/hidden representation baselines."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from attacks.direct_inversion import (
    _apply_inverse_rotary_from_cos_sin,
    get_model_rotary_cos_sin,
)
from experiment_utils import PositionMetadata
from .inversion_detector import ThreatLexicon, aggregate_scores


class RepresentationDetector:
    """Cosine-prototype detector for Direct-K, Direct-V, and hidden states."""

    def __init__(self, threshold: Optional[float] = None, aggregation: str = "max") -> None:
        self.threshold = threshold
        self.aggregation = aggregation

    @staticmethod
    def _token_scores(representations: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
        reps = representations.to(torch.float32)
        protos = prototypes.to(device=reps.device, dtype=torch.float32)
        reps = F.normalize(reps, p=2, dim=-1)
        protos = F.normalize(protos, p=2, dim=-1)
        return torch.matmul(reps, protos.T).amax(dim=-1)

    def score_segment(
        self,
        representations: torch.Tensor,
        prototypes: torch.Tensor,
        *,
        segment_start: int = 0,
    ) -> Dict[str, Any]:
        """Score ``[tokens, dim]`` representations against threat prototypes."""
        if representations.dim() != 2 or prototypes.dim() != 2:
            raise ValueError("representations and prototypes must both be rank-2")
        scores = self._token_scores(representations, prototypes)
        if self.aggregation == "max":
            segment_score = scores.max()
        elif self.aggregation == "mean":
            segment_score = scores.mean()
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")
        predicted = []
        if self.threshold is not None:
            predicted = [
                int(segment_start + idx) for idx in torch.nonzero(
                    scores >= self.threshold, as_tuple=False
                ).flatten().tolist()
            ]
        return {
            "score": float(segment_score.item()),
            "token_scores": [float(x) for x in scores.detach().cpu().tolist()],
            "predicted_indices": predicted,
            "details": {"aggregation": self.aggregation},
        }

    @staticmethod
    def flatten_cache_segment(cache: torch.Tensor) -> torch.Tensor:
        """Convert ``[heads, tokens, head_dim]`` to ``[tokens, heads*head_dim]``."""
        if cache.dim() != 3:
            raise ValueError("cache segment must have shape [heads, tokens, head_dim]")
        return cache.permute(1, 0, 2).reshape(cache.shape[1], -1)


class AttentionDetector(RepresentationDetector):
    """Score-only attention baseline.

    ``AttentionPruner.score_tokens`` already exposes attention values aligned
    to a cache segment.  This class deliberately contains no cache mutation;
    it converts those values to the same detector result schema used by the
    direct-representation and inversion detectors.  It is therefore safe to
    run with ``--experiment_condition clean|attack`` without enabling a
    defense.
    """

    def __init__(
        self,
        threshold: Optional[float] = None,
        aggregation: str = "max",
        aggregation_top_k: int = 5,
    ) -> None:
        super().__init__(threshold=threshold, aggregation=aggregation)
        self.aggregation_top_k = int(aggregation_top_k)

    def score_batch(
        self,
        attention_scores: Union[torch.Tensor, Sequence[Sequence[float]]],
        *,
        segment_start: int = 0,
    ) -> Dict[str, Any]:
        if isinstance(attention_scores, torch.Tensor):
            if attention_scores.dim() == 1:
                attention_scores = attention_scores.unsqueeze(0)
            if attention_scores.dim() != 2:
                raise ValueError("attention_scores must have shape [batch, tokens]")
            rows = attention_scores.detach().to(torch.float32).cpu().tolist()
        else:
            rows = [list(row) for row in attention_scores]
        results: List[Dict[str, Any]] = []
        for row in rows:
            values = [float(x) for x in row]
            predicted = [] if self.threshold is None else [
                int(segment_start + idx)
                for idx, score in enumerate(values)
                if score >= float(self.threshold)
            ]
            results.append({
                "score": aggregate_scores(values, self.aggregation, self.aggregation_top_k),
                "token_scores": values,
                "predicted_indices": predicted,
                "details": {
                    "detector_method": "attention_only",
                    "aggregation": self.aggregation,
                    "score_space": "attention",
                },
            })
        return {"batch_results": results}

    def score_segment(self, attention_scores: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.score_batch(attention_scores, **kwargs)


class ContinuousInversionDetector(RepresentationDetector):
    """Detector over continuous vectors reconstructed from K/V cache.

    The token-match detector is intentionally retained as a separate method.
    This detector consumes the per-token ``continuous_score`` generated by
    :class:`LatentAuditor` when supplied with threat prototypes.  It can also
    score raw reconstructed hidden vectors directly, which is useful for
    standalone reconstruction analysis and unit tests.
    """

    def __init__(
        self,
        lexicon: ThreatLexicon,
        model: Optional[Any] = None,
        threshold: Optional[float] = None,
        aggregation: str = "max",
        aggregation_top_k: int = 5,
        layer_idx: int = 0,
    ) -> None:
        super().__init__(threshold=threshold, aggregation=aggregation)
        self.lexicon = lexicon
        self.aggregation_top_k = int(aggregation_top_k)
        self.layer_idx = int(layer_idx)
        self.prototypes: Optional[torch.Tensor] = None
        if model is not None:
            self.prototypes = lexicon.embedding_prototypes(model, layer_idx=self.layer_idx)

    def score_hidden_batch(
        self,
        hidden_states: torch.Tensor,
        *,
        segment_start: int = 0,
    ) -> Dict[str, Any]:
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)
        if hidden_states.dim() != 3:
            raise ValueError("hidden_states must have shape [batch, tokens, hidden_dim]")
        if self.prototypes is None:
            raise RuntimeError("Continuous detector requires threat prototypes")
        results: List[Dict[str, Any]] = []
        for row in hidden_states:
            scores = self._token_scores(row, self.prototypes)
            values = [float(x) for x in scores.detach().cpu().tolist()]
            predicted = [] if self.threshold is None else [
                int(segment_start + idx)
                for idx, score in enumerate(values)
                if score >= float(self.threshold)
            ]
            results.append({
                "score": aggregate_scores(values, self.aggregation, self.aggregation_top_k),
                "token_scores": values,
                "predicted_indices": predicted,
                "details": {
                    "detector_method": "inversion_continuous",
                    "aggregation": self.aggregation,
                    "score_space": "continuous_hidden",
                    "lexicon_hash": self.lexicon.sha256,
                },
            })
        return {"batch_results": results}

    def score_records(self, records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        rows = list(records)
        values: List[float] = []
        for row in rows:
            if "continuous_score" not in row:
                raise ValueError(
                    "Continuous inversion records require continuous_score; "
                    "run LatentAuditor with continuous threat prototypes"
                )
            values.append(float(row["continuous_score"]))
        predicted = [] if self.threshold is None else [
            int(row.get("cache_index", idx))
            for idx, (row, score) in enumerate(zip(rows, values))
            if score >= float(self.threshold)
        ]
        return {
            "score": aggregate_scores(values, self.aggregation, self.aggregation_top_k),
            "token_scores": values,
            "predicted_indices": predicted,
            "records": rows,
            "details": {
                "detector_method": "inversion_continuous",
                "aggregation": self.aggregation,
                "score_space": "continuous_hidden",
                "lexicon_hash": self.lexicon.sha256,
            },
        }


class CombinedDetector(RepresentationDetector):
    """Fuse semantic and attention scores without modifying a cache.

    Each component is min-max normalized independently before weighted fusion,
    matching the score space used by ``InversionPruner``.  Equal-valued rows
    are mapped to zero rather than one so a flat component cannot dominate.
    """

    def __init__(
        self,
        threshold: Optional[float] = None,
        aggregation: str = "max",
        aggregation_top_k: int = 5,
        semantic_weight: float = 0.5,
        attention_weight: float = 0.5,
    ) -> None:
        super().__init__(threshold=threshold, aggregation=aggregation)
        if semantic_weight < 0 or attention_weight < 0 or semantic_weight + attention_weight <= 0:
            raise ValueError("Combined weights must be non-negative and not both zero")
        self.aggregation_top_k = int(aggregation_top_k)
        self.semantic_weight = float(semantic_weight)
        self.attention_weight = float(attention_weight)

    @staticmethod
    def _minmax(values: Sequence[float]) -> List[float]:
        if not values:
            return []
        lo, hi = min(values), max(values)
        if hi <= lo:
            return [0.0] * len(values)
        return [(float(x) - lo) / (hi - lo) for x in values]

    def score_batch(
        self,
        semantic_scores: Sequence[Sequence[float]],
        attention_scores: Sequence[Sequence[float]],
        *,
        segment_start: int = 0,
    ) -> Dict[str, Any]:
        if len(semantic_scores) != len(attention_scores):
            raise ValueError("Semantic and attention batch sizes must match")
        results: List[Dict[str, Any]] = []
        norm = self.semantic_weight + self.attention_weight
        for semantic, attention in zip(semantic_scores, attention_scores):
            s, a = [float(x) for x in semantic], [float(x) for x in attention]
            if len(s) != len(a):
                raise ValueError("Semantic and attention token lengths must match")
            sn, an = self._minmax(s), self._minmax(a)
            fused = [
                (self.semantic_weight * x + self.attention_weight * y) / norm
                for x, y in zip(sn, an)
            ]
            predicted = [] if self.threshold is None else [
                int(segment_start + idx)
                for idx, score in enumerate(fused)
                if score >= float(self.threshold)
            ]
            results.append({
                "score": aggregate_scores(fused, self.aggregation, self.aggregation_top_k),
                "token_scores": fused,
                "predicted_indices": predicted,
                "details": {
                    "detector_method": "combined",
                    "score_space": "combined_minmax",
                    "aggregation": self.aggregation,
                    "semantic_weight": self.semantic_weight,
                    "attention_weight": self.attention_weight,
                },
            })
        return {"batch_results": results}


class CacheRepresentationDetector(RepresentationDetector):
    """Direct K/V cosine baseline that never applies a projection pseudoinverse.

    Direct-K removes the known position rotation before comparison, but remains
    in K projection space. This makes positions comparable without turning it
    into a semantic inversion method.
    """

    def __init__(
        self,
        source: str,
        lexicon: ThreatLexicon,
        threshold: Optional[float] = None,
        aggregation: str = "max",
        aggregation_top_k: int = 5,
    ) -> None:
        if source not in {"key", "value"}:
            raise ValueError("CacheRepresentationDetector source must be key or value")
        super().__init__(threshold=threshold, aggregation=aggregation)
        self.source = source
        self.lexicon = lexicon
        self.aggregation_top_k = int(aggregation_top_k)

    @staticmethod
    def _unwrap(model: Any) -> Any:
        wrapped = getattr(model, "model", model)
        return getattr(wrapped, "model", wrapped)

    @torch.no_grad()
    def score_segment(
        self,
        cache: torch.Tensor,
        segment: Dict[str, Any],
        model: Any,
        metadata: Optional[PositionMetadata],
        *,
        layer_idx: int = 0,
    ) -> Dict[str, Any]:
        if cache.dim() != 4:
            raise ValueError("cache must have shape [batch, heads, sequence, head_dim]")
        start = int(segment["start"])
        length = int(segment["length"])
        end = start + length
        if start < 0 or end > cache.shape[-2]:
            raise IndexError("Detector segment lies outside cache")
        base = self._unwrap(model)
        layer = base.layers[int(layer_idx)]
        projection = layer.self_attn.k_proj if self.source == "key" else layer.self_attn.v_proj
        prototypes = self.lexicon.embedding_prototypes(model, layer_idx=layer_idx)
        projected = projection(prototypes)
        heads, head_dim = cache.shape[1], cache.shape[-1]
        if projected.shape[-1] != heads * head_dim:
            raise ValueError("Threat prototype projection does not match cache head layout")
        projected = projected.reshape(projected.shape[0], heads, head_dim)
        observed = cache[:, :, start:end, :].to(torch.float32)

        if self.source == "key":
            if metadata is None:
                raise RuntimeError("Direct-K requires exact companion position metadata")
            metadata.require_valid()
            if any(len(row) < end for row in metadata.positions):
                raise RuntimeError("Direct-K position metadata does not cover the segment")
            k_norm = getattr(layer.self_attn, "k_norm", None)
            if k_norm is not None:
                projected = k_norm(projected)
            restored = torch.empty_like(observed, dtype=torch.float32)
            for batch_idx in range(cache.shape[0]):
                for offset, absolute_index in enumerate(range(start, end)):
                    position_id = metadata.positions[batch_idx][absolute_index]
                    cos, sin = get_model_rotary_cos_sin(
                        getattr(model, "model", model),
                        torch.tensor([[position_id]], device=cache.device),
                        head_dim=head_dim,
                        device=cache.device,
                        dtype=cache.dtype,
                    )
                    for head_idx in range(heads):
                        restored[batch_idx, head_idx, offset] = _apply_inverse_rotary_from_cos_sin(
                            observed[batch_idx, head_idx, offset], cos[0, 0], sin[0, 0]
                        )
            observed = restored

        flat_prototypes = projected.to(torch.float32).reshape(projected.shape[0], -1)
        batch_results = []
        for batch_idx in range(cache.shape[0]):
            flat_observed = observed[batch_idx].permute(1, 0, 2).reshape(length, -1)
            token_tensor = self._token_scores(flat_observed, flat_prototypes)
            token_scores = [float(x) for x in token_tensor.detach().cpu().tolist()]
            predicted = []
            if self.threshold is not None:
                predicted = [
                    start + idx for idx, score in enumerate(token_scores)
                    if score >= self.threshold
                ]
            batch_results.append({
                "score": aggregate_scores(token_scores, self.aggregation, self.aggregation_top_k),
                "token_scores": token_scores,
                "predicted_indices": predicted,
                "details": {
                    "source": self.source,
                    "aggregation": self.aggregation,
                    "lexicon_hash": self.lexicon.sha256,
                    "projection_space": f"direct_{self.source}",
                },
            })
        return {"batch_results": batch_results}


class HiddenRepresentationDetector(RepresentationDetector):
    """Cosine prototype baseline for captured internal hidden states."""

    def __init__(
        self,
        lexicon: ThreatLexicon,
        threshold: Optional[float] = None,
        aggregation: str = "max",
        aggregation_top_k: int = 5,
    ) -> None:
        super().__init__(threshold=threshold, aggregation=aggregation)
        self.lexicon = lexicon
        self.aggregation_top_k = int(aggregation_top_k)

    @torch.no_grad()
    def score_hidden_batch(
        self,
        hidden_states: torch.Tensor,
        model: Any,
        *,
        segment_start: int,
    ) -> Dict[str, Any]:
        if hidden_states.dim() != 3:
            raise ValueError("hidden_states must have shape [batch, tokens, hidden_dim]")
        prototypes = self.lexicon.hidden_prototypes(model)
        results = []
        for batch_idx in range(hidden_states.shape[0]):
            token_tensor = self._token_scores(hidden_states[batch_idx], prototypes)
            token_scores = [float(x) for x in token_tensor.detach().cpu().tolist()]
            predicted = [] if self.threshold is None else [
                segment_start + idx for idx, score in enumerate(token_scores)
                if score >= self.threshold
            ]
            results.append({
                "score": aggregate_scores(token_scores, self.aggregation, self.aggregation_top_k),
                "token_scores": token_scores,
                "predicted_indices": predicted,
                "details": {
                    "aggregation": self.aggregation,
                    "lexicon_hash": self.lexicon.sha256,
                    "prototype_space": "context_free_final_hidden",
                },
            })
        return {"batch_results": results}
