"""Non-generative cache/hidden representation baselines."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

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
