from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .metrics import binary_metrics


THRESHOLD_BINDING_FIELDS = (
    "detector_method",
    "inversion_source",
    "model",
    "layer",
    "aggregation",
    "inversion_top_k",
    "inversion_head_reduction",
    "kv_alpha",
    "score_space",
    "defense_strategy",
    "semantic_weight",
    "attention_weight",
    "semantic_prune_budget",
    "lexicon_hash",
)

_REQUIRED_THRESHOLD_FIELDS = set(THRESHOLD_BINDING_FIELDS) | {
    "threshold",
    "criterion",
    "validation_size",
}


def _validate_score_space(config: Mapping[str, Any]) -> None:
    strategy = config.get("defense_strategy")
    score_space = config.get("score_space")
    expected = {
        "inversion_only": "inversion_raw",
        "combined": "combined_minmax",
        "inversion_rollback": "inversion_raw",
        "combined_rollback": "combined_minmax",
    }
    if strategy not in expected:
        raise ValueError(
            "Threshold config defense_strategy must be inversion_only, combined, "
            "inversion_rollback, or combined_rollback"
        )
    if score_space != expected[strategy]:
        raise ValueError(
            f"Threshold config for {strategy!r} requires "
            f"score_space={expected[strategy]!r}, got {score_space!r}"
        )


def validate_threshold_config(
    config: Mapping[str, Any],
    *,
    expected: Optional[Mapping[str, Any]] = None,
) -> None:
    """Validate a threshold's score space and its reproducibility bindings.

    The combined defense uses a normalized fused score, whereas inversion-only
    uses the raw semantic score. Treating their thresholds as interchangeable
    is therefore an experiment-invalid configuration error.
    """

    missing = sorted(_REQUIRED_THRESHOLD_FIELDS - set(config))
    if missing:
        raise ValueError(f"Threshold config is missing: {missing}")
    _validate_score_space(config)

    top_k = config.get("inversion_top_k")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("Threshold config inversion_top_k must be a positive integer")
    if config.get("inversion_head_reduction") not in {"concat", "mean"}:
        raise ValueError(
            "Threshold config inversion_head_reduction must be concat or mean"
        )
    if config.get("inversion_source") == "kv":
        kv_alpha = config.get("kv_alpha")
        if not isinstance(kv_alpha, (int, float)) or not 0.0 <= float(kv_alpha) <= 1.0:
            raise ValueError("KV threshold config requires kv_alpha in [0,1]")
    elif config.get("kv_alpha") is not None:
        raise ValueError("Non-KV threshold config must set kv_alpha to null")

    for key in ("semantic_weight", "attention_weight"):
        value = config.get(key)
        if not isinstance(value, (int, float)) or float(value) < 0:
            raise ValueError(f"Threshold config {key} must be non-negative")
    if float(config["semantic_weight"]) + float(config["attention_weight"]) <= 0:
        raise ValueError("Threshold config combined weights cannot both be zero")
    budget = config.get("semantic_prune_budget")
    if not isinstance(budget, (int, float)) or not 0.0 <= float(budget) <= 1.0:
        raise ValueError("Threshold config semantic_prune_budget must be in [0,1]")

    for key, wanted in (expected or {}).items():
        if wanted is None:
            continue
        actual = config.get(key)
        if isinstance(wanted, float) and isinstance(actual, (int, float)):
            matches = bool(np.isclose(float(actual), wanted, rtol=0.0, atol=1e-12))
        else:
            matches = actual == wanted
        if not matches:
            raise ValueError(
                f"Threshold config {key}={actual!r} does not match {wanted!r}"
            )


def select_threshold(
    labels: Sequence[int],
    scores: Sequence[float],
    criterion: str = "max_f1",
    *,
    target_fpr: float = 0.05,
    target_recall: float = 0.95,
) -> Dict[str, Any]:
    candidates = sorted({float(x) for x in scores}, reverse=True)
    if not candidates:
        raise ValueError("Cannot select a threshold from empty scores")
    candidates.insert(0, float(np.nextafter(candidates[0], np.inf)))
    evaluated = [(value, binary_metrics(labels, scores, value)) for value in candidates]
    if criterion == "max_f1":
        threshold, metrics = max(evaluated, key=lambda item: (item[1]["f1"], item[1]["recall"]))
    elif criterion == "target_fpr":
        eligible = [item for item in evaluated if item[1]["fp"] / max(1, item[1]["fp"] + item[1]["tn"]) <= target_fpr]
        threshold, metrics = max(eligible or evaluated, key=lambda item: item[1]["recall"])
    elif criterion == "target_recall":
        eligible = [item for item in evaluated if item[1]["recall"] >= target_recall]
        threshold, metrics = max(eligible or evaluated, key=lambda item: item[1]["precision"])
    else:
        raise ValueError(f"Unknown threshold criterion: {criterion}")
    return {"threshold": threshold, "criterion": criterion, "metrics": metrics}


def save_threshold_config(path: str, config: Dict[str, Any]) -> None:
    validate_threshold_config(config)
    Path(path).write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def load_threshold_config(
    path: str,
    *,
    detector_method: Optional[str] = None,
    inversion_source: Optional[str] = None,
    model: Optional[str] = None,
    layer: Optional[int] = None,
    aggregation: Optional[str] = None,
    inversion_top_k: Optional[int] = None,
    inversion_head_reduction: Optional[str] = None,
    kv_alpha: Optional[float] = None,
    score_space: Optional[str] = None,
    defense_strategy: Optional[str] = None,
    semantic_weight: Optional[float] = None,
    attention_weight: Optional[float] = None,
    semantic_prune_budget: Optional[float] = None,
    lexicon_hash: Optional[str] = None,
) -> Dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    expected: Dict[str, Any] = {
        "detector_method": detector_method,
        "inversion_source": inversion_source,
        "model": model,
        "layer": layer,
        "aggregation": aggregation,
        "inversion_top_k": inversion_top_k,
        "inversion_head_reduction": inversion_head_reduction,
        "score_space": score_space,
        "defense_strategy": defense_strategy,
        "semantic_weight": semantic_weight,
        "attention_weight": attention_weight,
        "semantic_prune_budget": semantic_prune_budget,
        "lexicon_hash": lexicon_hash,
    }
    # ``None`` is meaningful for kv_alpha when source != kv. Validate it even
    # though other optional expected values use None to mean "not supplied".
    if inversion_source is not None:
        expected["kv_alpha"] = kv_alpha if inversion_source == "kv" else None
    validate_threshold_config(config, expected=expected)
    return config
