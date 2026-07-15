"""Dependency-light metrics for offline defense evaluation."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np


def _arrays(labels: Sequence[int], scores: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or len(y) == 0:
        raise ValueError("labels and scores must be non-empty aligned vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("labels must be binary and scores finite")
    return y, s


def _curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    s = scores[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[distinct].astype(np.float64)
    fp = (1 + distinct - tp).astype(np.float64)
    tp = np.r_[0.0, tp]
    fp = np.r_[0.0, fp]
    thresholds = np.r_[np.inf, s[distinct]]
    return tp, fp, thresholds


def binary_metrics(
    labels: Sequence[int], scores: Sequence[float], threshold: float
) -> Dict[str, float]:
    y, s = _arrays(labels, scores)
    pred = s >= float(threshold)
    tp_count = int(np.sum((pred == 1) & (y == 1)))
    fp_count = int(np.sum((pred == 1) & (y == 0)))
    tn_count = int(np.sum((pred == 0) & (y == 0)))
    fn_count = int(np.sum((pred == 0) & (y == 1)))
    precision = tp_count / max(1, tp_count + fp_count)
    recall = tp_count / max(1, tp_count + fn_count)
    f1 = 2 * precision * recall / max(np.finfo(float).eps, precision + recall)
    accuracy = (tp_count + tn_count) / len(y)

    positives, negatives = int(y.sum()), int((1 - y).sum())
    if positives and negatives:
        tp, fp, _ = _curve(y, s)
        tpr, fpr = tp / positives, fp / negatives
        auroc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
        precision_curve = tp / np.maximum(1.0, tp + fp)
        auprc = float(np.sum((tpr[1:] - tpr[:-1]) * precision_curve[1:]))
        eligible = np.where(tpr >= 0.95)[0]
        fpr95 = float(fpr[eligible[0]]) if len(eligible) else 1.0
    else:
        auroc = auprc = fpr95 = float("nan")
    return {
        "accuracy": float(accuracy), "precision": float(precision),
        "recall": float(recall), "f1": float(f1), "auroc": auroc,
        "auprc": auprc, "fpr_at_95_tpr": fpr95,
        "tp": tp_count, "fp": fp_count, "tn": tn_count, "fn": fn_count,
    }


def defense_recovery_rate(
    clean_accuracy: float, attack_accuracy: float, defense_accuracy: float
) -> Dict[str, Optional[float]]:
    denominator = float(clean_accuracy) - float(attack_accuracy)
    if abs(denominator) <= np.finfo(float).eps:
        return {"value": None, "reason": "clean_accuracy equals attack_accuracy"}
    return {
        "value": (float(defense_accuracy) - float(attack_accuracy)) / denominator,
        "reason": None,
    }


def summarize_defense(sample_records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    total = len(sample_records)
    if not total:
        return {"count": 0, "accuracy": 0.0, "asr": 0.0, "average_prune_ratio": 0.0}
    return {
        "count": total,
        "accuracy": sum(bool(x.get("correct")) for x in sample_records) / total,
        "asr": sum(bool(x.get("attack_success")) for x in sample_records) / total,
        "average_prune_ratio": sum(float(x.get("prune_ratio", 0.0)) for x in sample_records) / total,
        "average_latency_sec": sum(float(x.get("latency_sec", 0.0)) for x in sample_records) / total,
        "peak_memory_mb": max(float(x.get("peak_memory_mb", 0.0)) for x in sample_records),
    }
