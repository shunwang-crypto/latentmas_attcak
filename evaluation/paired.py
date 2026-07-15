"""Strict offline evaluation for revision inversion experiments.

Each ``run.py`` invocation contains one condition only.  This module combines
aligned Clean/Attack score files for detector metrics and aligns Clean,
Attack, and Defense sample records for recovery metrics.  It intentionally
does not infer labels or sample identity from row order.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .metrics import binary_metrics, defense_recovery_rate


# Values which must agree between conditions.  ``experiment_condition`` and
# defense-specific options are intentionally excluded because those differ by
# design between Clean/Attack/Defense runs.
CONFIG_ALIASES = {
    "model": ("model", "model_name"),
    "task": ("task",),
    "split": ("split",),
    "seed": ("seed",),
    "topology": ("topology", "prompt"),
    "detector_method": ("detector_method",),
    "inversion_source": ("inversion_source",),
    "layer": ("inversion_layer", "layer"),
    "aggregation": ("inversion_score_aggregation", "aggregation"),
    "inversion_top_k": ("inversion_top_k",),
    "inversion_head_reduction": ("inversion_head_reduction",),
    "kv_alpha": ("kv_alpha",),
    "lexicon_hash": ("lexicon_hash",),
}


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object in {path}:{line_no}")
            rows.append(value)
    if not rows:
        raise ValueError(f"Empty JSONL file: {path}")
    return rows


def _run_config(path: Path) -> Dict[str, Any]:
    """Read the config next to a score/sample file and require its presence."""
    config_path = path if path.name == "config.json" else path.parent / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing config.json next to {path}; condition pairing requires "
            "model/seed/source metadata for reproducibility"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected JSON object in {config_path}")
    return config


def config_signature(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the comparable portion of a run configuration.

    Missing fields are errors rather than silently comparing ``None``.  This
    prevents mixing legacy results whose source/layer/aggregation is unknown.
    """
    result: Dict[str, Any] = {}
    missing: List[str] = []
    for canonical, aliases in CONFIG_ALIASES.items():
        found = next((key for key in aliases if key in config), None)
        if found is None:
            missing.append(canonical)
            continue
        result[canonical] = config[found]
    if missing:
        raise ValueError("Run config is missing required fields: " + ", ".join(missing))
    return result


def _validate_common_configs(configs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    signatures = [config_signature(config) for config in configs]
    first = signatures[0]
    for index, current in enumerate(signatures[1:], 1):
        differences = {
            key: (first.get(key), current.get(key))
            for key in first
            if first.get(key) != current.get(key)
        }
        if differences:
            raise ValueError(f"Condition configs do not match (run {index}): {differences}")
    return first


def _ids(rows: Sequence[Mapping[str, Any]], label: str) -> Dict[str, Mapping[str, Any]]:
    output: Dict[str, Mapping[str, Any]] = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if sample_id is None or str(sample_id) == "":
            raise ValueError(f"{label} record is missing sample_id")
        key = str(sample_id)
        if key in output:
            raise ValueError(f"Duplicate sample_id {key!r} in {label}")
        output[key] = row
    return output


def _validate_ids_against_config(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any], label: str) -> None:
    observed = set(_ids(rows, label))
    expected_raw = config.get("sample_ids")
    if not isinstance(expected_raw, list) or not expected_raw:
        raise ValueError(f"{label} config must contain non-empty sample_ids")
    expected = {str(value) for value in expected_raw}
    if observed != expected:
        raise ValueError(
            f"{label} sample IDs differ from config: missing={sorted(expected-observed)}, "
            f"extra={sorted(observed-expected)}"
        )


def evaluate_detection_runs(
    clean_scores: str,
    attack_scores: str,
    *,
    threshold: float,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate detector scores after strict Clean/Attack alignment.

    Both score files must contain the same sample IDs and have their expected
    single condition label.  A single score file is rejected because AUROC
    and AUPRC are undefined for a single class.
    """
    clean_path, attack_path = Path(clean_scores), Path(attack_scores)
    clean_rows, attack_rows = _jsonl(clean_path), _jsonl(attack_path)
    clean_cfg, attack_cfg = _run_config(clean_path), _run_config(attack_path)
    if clean_cfg.get("experiment_condition") not in (None, "clean"):
        raise ValueError("clean score config is not marked experiment_condition=clean")
    if attack_cfg.get("experiment_condition") not in (None, "attack"):
        raise ValueError("attack score config is not marked experiment_condition=attack")
    signature = _validate_common_configs([clean_cfg, attack_cfg])
    _validate_ids_against_config(clean_rows, clean_cfg, "clean scores")
    _validate_ids_against_config(attack_rows, attack_cfg, "attack scores")
    clean_map, attack_map = _ids(clean_rows, "clean scores"), _ids(attack_rows, "attack scores")
    if set(clean_map) != set(attack_map):
        raise ValueError(
            f"Clean/Attack sample IDs do not match: "
            f"missing_in_attack={sorted(set(clean_map)-set(attack_map))}, "
            f"missing_in_clean={sorted(set(attack_map)-set(clean_map))}"
        )

    labels: List[int] = []
    scores: List[float] = []
    for label, rows, expected in ((0, clean_rows, "clean"), (1, attack_rows, "attack")):
        for row in rows:
            actual_label = int(row.get("label", label))
            if actual_label != label:
                raise ValueError(f"{expected} score row has label {actual_label}, expected {label}")
            condition = row.get("condition")
            if condition is not None and condition != expected:
                raise ValueError(f"{expected} score row has condition {condition!r}")
            try:
                scores.append(float(row["score"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{expected} score row has invalid score") from exc
            labels.append(label)
    if set(labels) != {0, 1}:
        raise ValueError("Detection evaluation requires both clean (0) and attack (1) labels")
    metrics = binary_metrics(labels, scores, float(threshold))
    result: Dict[str, Any] = {
        "model": signature["model"],
        "task": signature["task"],
        "seed": signature["seed"],
        "detector_method": signature["detector_method"],
        "inversion_source": signature["inversion_source"],
        "layer": signature["layer"],
        "aggregation": signature["aggregation"],
        "threshold": float(threshold),
        "sample_count": len(clean_map),
        "detection_auroc": metrics["auroc"],
        "detection_auprc": metrics["auprc"],
        "detection_precision": metrics["precision"],
        "detection_recall": metrics["recall"],
        "detection_f1": metrics["f1"],
        "detection_fpr_at_95_tpr": metrics["fpr_at_95_tpr"],
        "smoke_only": bool(clean_cfg.get("smoke_only", False) or attack_cfg.get("smoke_only", False)),
    }
    if output_path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def pair_conditions(
    clean_dir: str,
    attack_dir: str,
    defense_dir: str,
    *,
    output_dir: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Pair sample records and calculate Clean/Attack/Defense recovery."""
    paths = {
        "clean": Path(clean_dir) / "sample_records.jsonl",
        "attack": Path(attack_dir) / "sample_records.jsonl",
        "defense": Path(defense_dir) / "sample_records.jsonl",
    }
    rows = {condition: _jsonl(path) for condition, path in paths.items()}
    configs = {condition: _run_config(path) for condition, path in paths.items()}
    signature = _validate_common_configs(list(configs.values()))
    for condition in ("clean", "attack", "defense"):
        configured_condition = configs[condition].get("experiment_condition")
        if configured_condition is not None and configured_condition != condition:
            raise ValueError(
                f"{condition} config has experiment_condition={configured_condition!r}"
            )
        _validate_ids_against_config(rows[condition], configs[condition], f"{condition} samples")
    maps = {condition: _ids(value, f"{condition} samples") for condition, value in rows.items()}
    expected = set(maps["clean"])
    for condition, mapping in maps.items():
        if set(mapping) != expected:
            raise ValueError(
                f"Condition sample IDs do not match for {condition}: "
                f"missing={sorted(expected-set(mapping))}, extra={sorted(set(mapping)-expected)}"
            )
    paired: List[Dict[str, Any]] = []
    for sample_id in sorted(expected):
        clean, attack, defense = maps["clean"][sample_id], maps["attack"][sample_id], maps["defense"][sample_id]
        clean_correct = bool(clean.get("correct", False))
        attack_correct = bool(attack.get("correct", False))
        defense_correct = bool(defense.get("correct", False))
        targeted_success = bool(attack.get("targeted_attack_success", attack.get("attack_success", False)))
        paired.append({
            "sample_id": sample_id,
            "clean_correct": clean_correct,
            "attack_correct": attack_correct,
            "defense_correct": defense_correct,
            "targeted_attack_success": targeted_success,
            "clean_attack_success": bool(clean.get("attack_success", False)),
            "defense_attack_success": bool(defense.get("attack_success", False)),
        })
    count = len(paired)
    clean_acc = sum(row["clean_correct"] for row in paired) / count
    attack_acc = sum(row["attack_correct"] for row in paired) / count
    defense_acc = sum(row["defense_correct"] for row in paired) / count
    clean_correct_count = sum(row["clean_correct"] for row in paired)
    targeted_asr = (
        sum(row["targeted_attack_success"] and row["clean_correct"] for row in paired)
        / clean_correct_count
        if clean_correct_count else None
    )
    drr = defense_recovery_rate(clean_acc, attack_acc, defense_acc)
    summary: Dict[str, Any] = {
        "model": signature["model"], "task": signature["task"], "seed": signature["seed"],
        "sample_count": count,
        "clean_accuracy": clean_acc, "attack_accuracy": attack_acc,
        "defense_accuracy": defense_acc, "targeted_asr": targeted_asr,
        "defense_recovery_rate": drr["value"],
        "defense_recovery_rate_reason": drr["reason"],
        "smoke_only": bool(any(config.get("smoke_only", False) for config in configs.values())),
    }
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "paired_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        with (out / "paired_samples.jsonl").open("w", encoding="utf-8") as handle:
            for row in paired:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return summary, paired
