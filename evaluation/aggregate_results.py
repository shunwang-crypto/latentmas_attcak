from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def _read_results(root: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in Path(root).rglob("results.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["result_dir"] = str(path.parent)
        rows.append(row)
    return rows


def _write(path: Path, rows: Iterable[Dict[str, Any]], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Do not silently emit empty cells when a producer has not generated a
    # metric.  ``unavailable`` is explicit and keeps historical result files
    # aggregatable while making missing upstream fields visible.
    normalised: List[Dict[str, Any]] = []
    for row in rows:
        value = dict(row)
        for field in fields:
            value.setdefault(field, "unavailable")
        normalised.append(value)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(normalised)


def aggregate(root: str, output_dir: str) -> None:
    rows = _read_results(root)
    out = Path(output_dir)
    common = ["model", "task", "seed", "detector_method", "inversion_source", "result_dir"]
    _write(out / "reconstruction_metrics.csv", rows, common + ["top1_accuracy", "top5_accuracy", "semantic_similarity"])
    _write(out / "detection_metrics.csv", rows, common + ["detection_auroc", "detection_auprc", "detection_precision", "detection_recall", "detection_f1", "detection_fpr_at_95_tpr"])
    _write(out / "defense_metrics.csv", rows, common + ["accuracy", "attack_success_rate", "defense_recovery_rate", "average_prune_ratio"])
    _write(out / "backbone_metrics.csv", rows, common + ["accuracy", "attack_success_rate", "detection_auroc", "detection_f1"])
