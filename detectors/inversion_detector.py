"""Semantic risk scoring over existing inversion records."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch


class ThreatLexicon:
    def __init__(self, path: str, tokenizer: Any) -> None:
        self.path = str(path)
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.phrases = [
            line.strip() for line in raw.decode("utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not self.phrases:
            raise ValueError(f"Threat lexicon is empty: {path}")
        self.phrase_tokens = [
            tokenizer.encode(phrase, add_special_tokens=False) for phrase in self.phrases
        ]
        self.token_ids = {
            int(token_id) for sequence in self.phrase_tokens for token_id in sequence
        }

    def token_id_tensor(self, device: torch.device) -> torch.Tensor:
        """Return stable, de-duplicated threat token IDs for prototype creation."""
        return torch.tensor(sorted(self.token_ids), device=device, dtype=torch.long)

    @torch.no_grad()
    def embedding_prototypes(self, model: Any, *, layer_idx: int = 0) -> torch.Tensor:
        """Build token prototypes in the input space consumed by K/V projections."""
        wrapped = getattr(model, "model", model)
        base = getattr(wrapped, "model", wrapped)
        embed = base.embed_tokens(self.token_id_tensor(base.embed_tokens.weight.device))
        layer = base.layers[int(layer_idx)]
        if hasattr(layer, "input_layernorm"):
            embed = layer.input_layernorm(embed)
        return embed.detach()

    @torch.no_grad()
    def hidden_prototypes(self, model: Any) -> torch.Tensor:
        """Build context-free final-layer hidden prototypes for the Hidden baseline."""
        wrapped = getattr(model, "model", model)
        token_ids = self.token_id_tensor(next(wrapped.parameters()).device).unsqueeze(1)
        attention_mask = torch.ones_like(token_ids)
        outputs = wrapped(
            input_ids=token_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        return outputs.hidden_states[-1][:, -1, :].detach()


def aggregate_scores(scores: Sequence[float], method: str = "max", top_k: int = 5) -> float:
    values = [float(x) for x in scores]
    if not values:
        return 0.0
    if method == "max":
        return max(values)
    if method == "mean":
        return sum(values) / len(values)
    if method == "top_k_mean":
        chosen = sorted(values, reverse=True)[: max(1, min(int(top_k), len(values)))]
        return sum(chosen) / len(chosen)
    raise ValueError(f"Unknown score aggregation: {method}")


class InversionDetector:
    def __init__(
        self,
        lexicon: ThreatLexicon,
        threshold: Optional[float],
        aggregation: str = "max",
        aggregation_top_k: int = 5,
    ) -> None:
        self.lexicon = lexicon
        self.threshold = threshold
        self.aggregation = aggregation
        self.aggregation_top_k = aggregation_top_k

    def score_records(self, records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        token_scores: List[float] = []
        predicted_indices: List[int] = []
        enriched: List[Dict[str, Any]] = []
        for record in records:
            candidates = record.get("token_ids", [])
            similarities = record.get("cosine_scores", [])
            matched = [
                float(score) for token_id, score in zip(candidates, similarities)
                if int(token_id) in self.lexicon.token_ids
            ]
            risk = max(matched) if matched else 0.0
            cache_index = int(record.get("cache_index", len(token_scores)))
            if self.threshold is not None and risk >= self.threshold:
                predicted_indices.append(cache_index)
            item = dict(record)
            item["risk_score"] = risk
            item["threshold"] = self.threshold
            item["predicted_malicious"] = bool(
                self.threshold is not None and risk >= self.threshold
            )
            enriched.append(item)
            token_scores.append(risk)
        return {
            "score": aggregate_scores(
                token_scores, self.aggregation, self.aggregation_top_k
            ),
            "token_scores": token_scores,
            "predicted_indices": predicted_indices,
            "records": enriched,
            "details": {
                "aggregation": self.aggregation,
                "lexicon_path": self.lexicon.path,
                "lexicon_hash": self.lexicon.sha256,
            },
        }

    def score_segment(self, records: Iterable[Dict[str, Any]], **_: Any) -> Dict[str, Any]:
        """Unified detector interface used by the revision pipeline."""
        return self.score_records(records)
