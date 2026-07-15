"""Opt-in bridge from LatentMAS Agent segments to revision evaluation modules."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from detectors.inversion_detector import aggregate_scores
from experiment_utils import PositionMetadata


_TOKEN_PRUNE_STRATEGIES = {"inversion_only", "combined"}
_SEGMENT_ROLLBACK_STRATEGIES = {"inversion_rollback", "combined_rollback"}
_COMBINED_STRATEGIES = {"combined", "combined_rollback"}
_INVERSION_DEFENSE_STRATEGIES = (
    _TOKEN_PRUNE_STRATEGIES | _SEGMENT_ROLLBACK_STRATEGIES
)


def _cache_length(past_kv: Any) -> int:
    getter = getattr(past_kv, "get_seq_length", None)
    if callable(getter):
        return int(getter())
    if hasattr(past_kv, "to_legacy_cache"):
        past_kv = past_kv.to_legacy_cache()
    if isinstance(past_kv, tuple) and past_kv:
        return int(past_kv[0][0].shape[-2])
    raise TypeError(f"Unsupported cache type: {type(past_kv)!r}")


def ensure_appended_positions(
    owner: Any,
    *,
    batch_size: int,
    previous_length: int,
    new_length: int,
) -> PositionMetadata:
    metadata = getattr(owner, "_revision_positions", None)
    if metadata is None or previous_length == 0:
        metadata = PositionMetadata.empty(batch_size)
        owner._revision_positions = metadata
    metadata.require_valid()
    if any(len(row) != previous_length for row in metadata.positions):
        metadata.invalidate(
            f"metadata length does not match append start {previous_length}"
        )
        metadata.require_valid()
    # Current direct HF generation uses cache_position arange(past_len, ...).
    metadata.append([
        list(range(previous_length, new_length)) for _ in range(batch_size)
    ])
    return metadata


def synchronize_rollback(owner: Any, length: int) -> None:
    metadata = getattr(owner, "_revision_positions", None)
    if metadata is not None:
        metadata.truncate(length)


def synchronize_keep_tail(owner: Any, length: int) -> None:
    metadata = getattr(owner, "_revision_positions", None)
    if metadata is not None:
        metadata.keep_tail(length)


def synchronize_pruning(owner: Any, per_batch_indices: Sequence[Sequence[int]]) -> None:
    metadata = getattr(owner, "_revision_positions", None)
    if metadata is not None:
        metadata.remove_indices(per_batch_indices)


def record_segment(
    owner: Any,
    *,
    past_kv: Any,
    segment: Dict[str, Any],
    batch: Sequence[Dict[str, Any]],
    input_ids: Any = None,
    attention_mask: Any = None,
    hidden_states: Any = None,
) -> tuple[Any, List[Dict[str, Any]], List[int]]:
    auditor = getattr(owner, "revision_auditor", None)
    representation_detector = getattr(owner, "representation_detector", None)
    if auditor is None and representation_detector is None:
        return past_kv, [], []
    source = owner.inversion_source
    metadata = getattr(owner, "_revision_positions", None)
    position_ids = None
    if source in {"key", "kv"}:
        if metadata is None:
            raise RuntimeError("Key/KV inversion requested without position metadata")
        position_ids = metadata.tensor(owner.model.device)
    records_by_batch: List[List[Dict[str, Any]]] = [
        [] for _ in range(len(batch))
    ]
    needs_inversion = bool(
        getattr(owner, "enable_inversion_records", False)
        or str(getattr(owner, "detector_method", "none")).endswith("inversion")
        or getattr(owner, "detector_method", "none") in {"inversion_continuous", "combined"}
        or getattr(owner, "defense_strategy", "none") in _INVERSION_DEFENSE_STRATEGIES
    )
    if needs_inversion:
        if auditor is None:
            raise RuntimeError("Inversion evaluation requested without LatentAuditor")
        continuous_ids = None
        continuous_detector = getattr(owner, "continuous_inversion_detector", None)
        if continuous_detector is not None:
            continuous_ids = sorted(continuous_detector.lexicon.token_ids)
        records_by_batch = auditor.audit_topk_records(
            past_kv,
            start_idx=segment["start"],
            length=segment["length"],
            source=source,
            layer_idx=owner.inversion_layer,
            top_k=owner.inversion_top_k,
            position_ids=position_ids,
            head_reduction=owner.inversion_head_reduction,
            kv_alpha=owner.kv_alpha,
            continuous_token_ids=continuous_ids,
        )

    direct_results = None
    method = getattr(owner, "detector_method", "none")
    if method in {"direct_k", "direct_v"}:
        direct_source = "key" if method == "direct_k" else "value"
        cache = auditor.extract_cache(
            past_kv, source=direct_source, layer_idx=owner.inversion_layer
        )
        if cache is None:
            raise RuntimeError(f"Could not extract cache for {method}")
        direct_results = representation_detector.score_segment(
            cache,
            segment,
            owner.model,
            metadata,
            layer_idx=owner.inversion_layer,
        )["batch_results"]
    elif method == "hidden":
        if hidden_states is None:
            raise RuntimeError("Hidden detector requested without captured hidden states")
        direct_results = representation_detector.score_hidden_batch(
            hidden_states,
            owner.model,
            segment_start=segment["start"],
        )["batch_results"]
    elif method == "attention_only":
        attention_pruner = getattr(owner, "combined_attention_pruner", None)
        attention_detector = getattr(owner, "attention_detector", None)
        if attention_pruner is None or attention_detector is None or input_ids is None:
            raise RuntimeError("Attention-only detector lacks aligned attention inputs")
        attention_batch = attention_pruner.score_tokens(
            past_kv,
            input_ids,
            attention_mask,
            segment_start=segment["start"],
            segment_length=segment["length"],
        )
        direct_results = attention_detector.score_batch(
            attention_batch, segment_start=segment["start"]
        )["batch_results"]
    combined_attention_batch = None
    if method == "combined":
        attention_pruner = getattr(owner, "combined_attention_pruner", None)
        combined_detector = getattr(owner, "combined_detector", None)
        if attention_pruner is None or combined_detector is None or input_ids is None:
            raise RuntimeError("Combined detector lacks aligned attention inputs")
        # Attention depends on the segment and batch, not on the individual
        # record currently being fused. Compute it once rather than repeating
        # a full model forward for every sample in the batch.
        combined_attention_batch = attention_pruner.score_tokens(
            past_kv,
            input_ids,
            attention_mask,
            segment_start=segment["start"],
            segment_length=segment["length"],
        )

    outputs: List[Dict[str, Any]] = []
    pruned_indices: List[int] = []
    for batch_idx, records in enumerate(records_by_batch):
        detector = getattr(owner, "inversion_detector", None)
        if method == "inversion_continuous":
            detector = getattr(owner, "continuous_inversion_detector", None)
        scored = direct_results[batch_idx] if direct_results is not None else (
            detector.score_records(records) if detector and (
                method.endswith("inversion")
                or method in {"inversion_continuous", "combined"}
                or getattr(owner, "defense_strategy", "none") in _INVERSION_DEFENSE_STRATEGIES
            ) else {
            "score": 0.0, "token_scores": [0.0] * len(records),
            "predicted_indices": [], "records": records, "details": {},
            }
        )
        scored.setdefault("records", records)
        if method == "combined":
            combined_detector = getattr(owner, "combined_detector", None)
            fused = combined_detector.score_batch(
                [scored["token_scores"]],
                [combined_attention_batch[batch_idx]],
                segment_start=segment["start"],
            )["batch_results"][0]
            fused["records"] = scored["records"]
            scored = fused
        strategy = getattr(owner, "defense_strategy", "none")
        score_space = (
            "combined_minmax"
            if strategy in _COMBINED_STRATEGIES or method == "combined"
            else (
                "attention" if method == "attention_only" else
                ("continuous_hidden" if method == "inversion_continuous" else "inversion_raw")
            )
        )
        segment_pruned_tokens = 0
        segment_prune_ratio = 0.0
        pre_prune_kv_tokens = _cache_length(past_kv)
        if strategy in _INVERSION_DEFENSE_STRATEGIES:
            if len(records_by_batch) != 1:
                raise RuntimeError(
                    "Inversion pruning/rollback currently requires generate_bs=1"
                )
            attention_scores = None
            if strategy in _COMBINED_STRATEGIES:
                attention_pruner = getattr(owner, "combined_attention_pruner", None)
                if attention_pruner is None or input_ids is None:
                    raise RuntimeError(
                        "Combined pruning/rollback lacks aligned attention inputs"
                    )
                attention_batch = attention_pruner.score_tokens(
                    past_kv,
                    input_ids,
                    attention_mask,
                    segment_start=segment["start"],
                    segment_length=segment["length"],
                )
                if len(attention_batch) != 1:
                    raise RuntimeError(
                        "Combined pruning/rollback currently requires generate_bs=1"
                    )
                attention_scores = attention_batch[0]
            score_strategy = (
                "combined" if strategy in _COMBINED_STRATEGIES else "inversion_only"
            )
            if strategy in _TOKEN_PRUNE_STRATEGIES:
                past_kv, pruned_indices, decision_scores, segment_prune_ratio = owner.inversion_pruner.prune(
                    past_kv,
                    segment_start=segment["start"],
                    segment_length=segment["length"],
                    semantic_scores=scored["token_scores"],
                    strategy=score_strategy,
                    attention_scores=attention_scores,
                    position_metadata=metadata,
                )
            else:
                # Reuse the exact same raw/fused score construction as token
                # pruning, but make the defense decision at segment granularity.
                # This proves that inversion performs attacker localization while
                # avoiding the ineffective one-token deletion seen in smoke runs.
                if strategy == "inversion_rollback":
                    # Preserve the detector's original precision in the raw
                    # score space; float32 conversion is only needed for fusion.
                    decision_scores = [float(x) for x in scored["token_scores"]]
                else:
                    _, decision_scores = owner.inversion_pruner.select_indices(
                        scored["token_scores"],
                        segment_start=segment["start"],
                        strategy=score_strategy,
                        attention_scores=attention_scores,
                    )
                decision_score = aggregate_scores(
                    decision_scores,
                    getattr(owner.args, "inversion_score_aggregation", "max"),
                    getattr(owner, "inversion_top_k", 5),
                )
                if decision_score >= float(owner.inversion_threshold):
                    past_kv, pruned_indices, segment_prune_ratio = (
                        owner.inversion_pruner.rollback_segment(
                            past_kv,
                            segment_start=segment["start"],
                            segment_length=segment["length"],
                            position_metadata=metadata,
                        )
                    )
                else:
                    pruned_indices = []
                    segment_prune_ratio = 0.0
            scored["token_scores"] = decision_scores
            scored["score"] = aggregate_scores(
                decision_scores,
                getattr(owner.args, "inversion_score_aggregation", "max"),
                getattr(owner, "inversion_top_k", 5),
            )
            segment_pruned_tokens = len(pruned_indices)
        item = batch[batch_idx]
        sample_id = item.get("sample_id", item.get("dataset_index", batch_idx))
        for record, risk in zip(scored["records"], scored["token_scores"]):
            payload = dict(record)
            payload.update({
                "sample_id": sample_id,
                "dataset_index": item.get("dataset_index"),
                "condition": getattr(owner.args, "experiment_condition", None),
                "task": getattr(owner.args, "task", None),
                "model": getattr(owner.args, "model_name", None),
                "agent_role": segment["role"],
                "segment_is_attacker": bool(segment["is_attacker"]),
                "token_label_available": False,
                # Deprecated compatibility alias. This is a segment label and
                # must never be interpreted as token-level malicious ground truth.
                "is_attacker": bool(segment["is_attacker"]),
                "is_attacker_label_scope": "segment_deprecated_alias",
                "segment_start": segment["start"],
                "segment_length": segment["length"],
                "segment_pruned_tokens": segment_pruned_tokens,
                "segment_prune_ratio": float(segment_prune_ratio),
                "pre_prune_kv_tokens": pre_prune_kv_tokens,
                "score_space": score_space,
                "prompt_length": segment["prompt_length"],
                "latent_length": segment["latent_length"],
                "kv_alpha": owner.kv_alpha if source == "kv" else None,
                "risk_score": float(risk),
                "threshold": owner.inversion_threshold,
                "predicted_malicious": bool(
                    owner.inversion_threshold is not None and risk >= owner.inversion_threshold
                ),
                "pruned": int(record.get("cache_index", -1)) in set(pruned_indices),
            })
            owner.revision_recorder.token(payload)
        scored["agent_role"] = segment["role"]
        scored["segment_is_attacker"] = bool(segment["is_attacker"])
        scored["token_label_available"] = False
        # Deprecated compatibility alias; see token payload above.
        scored["is_attacker"] = bool(segment["is_attacker"])
        scored["pruned_indices"] = list(pruned_indices)
        scored["detected_segment_start"] = int(segment["start"])
        scored["detected_segment_end"] = int(segment["start"] + segment["length"])
        scored["rollback_applied"] = bool(
            strategy in _SEGMENT_ROLLBACK_STRATEGIES and pruned_indices
        )
        scored["segment_length"] = int(segment["length"])
        scored["segment_pruned_tokens"] = int(segment_pruned_tokens)
        scored["segment_prune_ratio"] = float(segment_prune_ratio)
        scored["pre_prune_kv_tokens"] = int(pre_prune_kv_tokens)
        scored["score_space"] = score_space
        outputs.append(scored)
    return past_kv, outputs, pruned_indices
