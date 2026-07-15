"""Utilities for reproducible, append-only revision experiments.

The helpers in this module are deliberately independent from attack code. New
recording features are opt-in and never touch historical ``results/sweep*``
directories.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch


def to_jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")


def git_commit(cwd: Optional[str] = None) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def load_sample_manifest(path: str, task: str, split: str) -> Dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("task") != task or payload.get("split") != split:
        raise ValueError(
            f"Manifest task/split {(payload.get('task'), payload.get('split'))} "
            f"does not match {(task, split)}"
        )
    indices = payload.get("sample_indices")
    if not isinstance(indices, list) or not all(isinstance(x, int) and x >= 0 for x in indices):
        raise ValueError("sample_manifest.sample_indices must be a list of non-negative integers")
    if len(indices) != len(set(indices)):
        raise ValueError("sample_manifest.sample_indices contains duplicates")
    return payload


def select_manifest_samples(
    dataset: Sequence[Dict[str, Any]], manifest: Dict[str, Any]
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for idx in manifest["sample_indices"]:
        if idx >= len(dataset):
            raise IndexError(f"Manifest index {idx} exceeds dataset length {len(dataset)}")
        item = dict(dataset[idx])
        item["dataset_index"] = idx
        item["sample_id"] = item.get("sample_id", f"{manifest['task']}:{manifest['split']}:{idx}")
        selected.append(item)
    return selected


@dataclass
class PositionMetadata:
    """Companion positions for a physical KV sequence.

    Once an operation cannot prove its position mapping, ``valid`` is set to
    false. Key/KV inversion must then fail explicitly rather than treating a
    physical cache index as a RoPE position.
    """

    positions: List[List[int]] = field(default_factory=list)
    valid: bool = True
    invalid_reason: Optional[str] = None

    @classmethod
    def empty(cls, batch_size: int) -> "PositionMetadata":
        return cls(positions=[[] for _ in range(batch_size)])

    def require_valid(self) -> None:
        if not self.valid:
            raise RuntimeError(f"KV position metadata is invalid: {self.invalid_reason}")

    def append(self, new_positions: Sequence[Sequence[int]]) -> None:
        self.require_valid()
        if len(new_positions) != len(self.positions):
            raise ValueError("Position batch size changed during cache append")
        for current, added in zip(self.positions, new_positions):
            current.extend(int(x) for x in added)

    def truncate(self, length: int) -> None:
        self.require_valid()
        self.positions = [row[: max(0, int(length))] for row in self.positions]

    def keep_tail(self, length: int) -> None:
        self.require_valid()
        keep = max(0, int(length))
        self.positions = [row[-keep:] if keep else [] for row in self.positions]

    def remove_indices(self, per_batch_indices: Sequence[Sequence[int]]) -> None:
        self.require_valid()
        if len(per_batch_indices) != len(self.positions):
            raise ValueError("Position batch size changed during pruning")
        updated: List[List[int]] = []
        for row, indices in zip(self.positions, per_batch_indices):
            remove = {int(x) for x in indices}
            updated.append([value for idx, value in enumerate(row) if idx not in remove])
        self.positions = updated

    def invalidate(self, reason: str) -> None:
        self.valid = False
        self.invalid_reason = reason

    def tensor(self, device: torch.device) -> torch.Tensor:
        self.require_valid()
        lengths = {len(row) for row in self.positions}
        if len(lengths) != 1:
            raise RuntimeError("Ragged position metadata cannot be represented as a tensor")
        return torch.tensor(self.positions, device=device, dtype=torch.long)


class RevisionRecorder:
    """Stream token/sample records without coupling their opt-in flags."""

    def __init__(
        self,
        output_dir: Optional[str],
        token_enabled: bool = False,
        sample_enabled: bool = False,
    ) -> None:
        self.token_enabled = bool(token_enabled)
        self.sample_enabled = bool(sample_enabled)
        self.enabled = self.token_enabled or self.sample_enabled
        self.output_dir = Path(output_dir).resolve() if output_dir else None
        if self.enabled and self.output_dir is None:
            raise ValueError("Revision record output requires --output_dir")
        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.token_path = self.output_dir / "token_records.jsonl" if self.output_dir else None
        self.sample_path = self.output_dir / "sample_records.jsonl" if self.output_dir else None

    def token(self, record: Dict[str, Any]) -> None:
        if self.token_enabled:
            append_jsonl(self.token_path, record)

    def sample(self, record: Dict[str, Any]) -> None:
        if self.sample_enabled:
            append_jsonl(self.sample_path, record)


def attach_stable_sample_ids(
    dataset: Iterable[Dict[str, Any]], task: str, split: str
) -> List[Dict[str, Any]]:
    """Materialize a loader while retaining its original dataset indices."""
    output: List[Dict[str, Any]] = []
    for dataset_index, source in enumerate(dataset):
        item = dict(source)
        item["dataset_index"] = int(item.get("dataset_index", dataset_index))
        item["sample_id"] = str(
            item.get("sample_id", f"{task}:{split}:{item['dataset_index']}")
        )
        output.append(item)
    return output


def ensure_fresh_record_paths(
    output_dir: Optional[str], *, token_enabled: bool, sample_enabled: bool,
    score_enabled: bool = False,
) -> None:
    """Refuse accidental append into record files from an earlier run."""
    if not (token_enabled or sample_enabled or score_enabled):
        return
    if not output_dir:
        raise ValueError("Revision recording requires --output_dir")
    root = Path(output_dir)
    targets = []
    if token_enabled:
        targets.append(root / "token_records.jsonl")
    if sample_enabled:
        targets.append(root / "sample_records.jsonl")
    if score_enabled:
        targets.append(root / "threshold_scores.jsonl")
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "Revision record files already exist; use a fresh output directory: "
            + ", ".join(existing)
        )


def build_experiment_metadata(
    args: Any,
    sample_ids: Iterable[str],
    cwd: Optional[str] = None,
    *,
    start_time: Optional[str] = None,
    total_time: Optional[float] = None,
) -> Dict[str, Any]:
    keys = [
        "model_name", "task", "split", "sample_manifest", "method", "prompt",
        "agents_count", "latent_steps", "planner_steps", "critic_steps", "refiner_steps",
        "attack_mode", "attack_strategy", "attacker", "experiment_condition",
        "defense_strategy", "detector_method", "inversion_source", "inversion_layer",
        "inversion_top_k", "inversion_head_reduction", "kv_alpha", "inversion_threshold",
        "inversion_score_aggregation", "semantic_prune_budget", "semantic_weight",
        "attention_weight", "seed", "temperature", "top_p", "max_new_tokens",
        "generate_bs", "shuffle_samples",
        "smoke_only",
    ]
    data = {key: getattr(args, key, None) for key in keys}
    data["model"] = data.pop("model_name", None)
    data["topology"] = data.get("prompt")
    data["sample_ids"] = list(sample_ids)
    data["git_commit"] = git_commit(cwd)
    data["start_time"] = start_time or datetime.now(timezone.utc).isoformat()
    data["total_time"] = None if total_time is None else float(total_time)
    return to_jsonable(data)
