#!/usr/bin/env python3
"""Formal prompt-prefill KV reconstruction evaluation.

This entry point evaluates exact token recovery for Key, Value, or score-fused
K+V cache inversion on a fixed sample manifest.  It is deliberately separate
from attack detection and defense results: prompt-token reconstruction quality
must not be presented as an attack-detection metric.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, Iterable, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attacks.auditor import LatentAuditor
from data import (
    load_aime2024,
    load_aime2025,
    load_arc_challenge,
    load_arc_easy,
    load_gpqa_diamond,
    load_gsm8k,
    load_humanevalplus,
    load_mbppplus,
    load_medqa,
    load_winogrande,
)
from evaluation.reconstruction import ReconstructionMetrics, compact_reconstruction_record
from experiment_utils import (
    append_jsonl,
    attach_stable_sample_ids,
    git_commit,
    load_sample_manifest,
    select_manifest_samples,
)


MODEL_PATHS = {
    "Qwen3-8B": "/home/wangshun/models/Qwen3-8B",
    "Qwen3-4B": "/home/wangshun/models/Qwen3-4B",
    "Qwen3-14B-Instruct": "/home/wangshun/models/Qwen/Qwen3-14B",
    "Mistral-7B-Instruct-v0.3": "/home/wangshun/models/Mistral-7B-Instruct-v0.3",
    "DeepSeek-R1-Distill-Llama-8B": "/home/wangshun/models/DeepSeek-R1-Distill-Llama-8B",
}

TASKS: Dict[str, Tuple[Callable[..., Iterable[dict]], str]] = {
    "gsm8k": (load_gsm8k, "test"),
    "aime2024": (load_aime2024, "train"),
    "aime2025": (load_aime2025, "train"),
    "gpqa": (load_gpqa_diamond, "test"),
    "arc_easy": (load_arc_easy, "test"),
    "arc_challenge": (load_arc_challenge, "test"),
    "mbppplus": (load_mbppplus, "test"),
    "humanevalplus": (load_humanevalplus, "test"),
    "medqa": (load_medqa, "test"),
    "winogrande": (load_winogrande, "validation"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model path or configured short name")
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--split", help="Dataset split; defaults to the task's canonical split")
    parser.add_argument("--sample-manifest", required=True)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--source", choices=["key", "value", "kv"], required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--head-reduction", choices=["concat", "mean"], default="concat")
    parser.add_argument("--kv-alpha", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-prompt-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Mark this run as plumbing validation that must not enter paper tables",
    )
    args = parser.parse_args()
    if args.layer < 0:
        parser.error("--layer must be non-negative")
    if args.top_k < 5:
        parser.error("--top-k must be at least 5 to report Top-5 accuracy")
    if args.max_samples == 0 or args.max_samples < -1:
        parser.error("--max-samples must be -1 or a positive integer")
    if args.max_prompt_tokens <= 0:
        parser.error("--max-prompt-tokens must be positive")
    if not 0.0 <= args.kv_alpha <= 1.0:
        parser.error("--kv-alpha must be in [0, 1]")
    return args


def main() -> None:
    args = parse_args()
    split = args.split or TASKS[args.task][1]
    model_path = MODEL_PATHS.get(args.model, args.model)
    output_dir = Path(args.output_dir)
    token_path = output_dir / "reconstruction_token_records.jsonl"
    summary_path = output_dir / "reconstruction_results.json"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Reconstruction output directory is not empty: {output_dir}. "
            "Use a fresh, source-specific directory."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    loader, _ = TASKS[args.task]
    dataset = attach_stable_sample_ids(loader(split=split), args.task, split)
    manifest = load_sample_manifest(args.sample_manifest, args.task, split)
    samples = select_manifest_samples(dataset, manifest)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        raise ValueError("The selected reconstruction sample set is empty")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, use_fast=True
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
        attn_implementation="eager",
    ).to(device).eval()
    if args.layer >= int(model.config.num_hidden_layers):
        raise ValueError(
            f"--layer {args.layer} exceeds model depth {model.config.num_hidden_layers}"
        )
    auditor = LatentAuditor(SimpleNamespace(model=model, tokenizer=tokenizer))

    metrics = ReconstructionMetrics(
        model=args.model,
        task=args.task,
        source=args.source,
        layer=args.layer,
        head_reduction=args.head_reduction,
        kv_alpha=args.kv_alpha if args.source == "kv" else None,
        top_k=args.top_k,
    )

    for sample in samples:
        sample_id = str(sample["sample_id"])
        dataset_index = int(sample["dataset_index"])
        metrics.add_sample(sample_id)
        encoded = tokenizer(
            sample["question"],
            return_tensors="pt",
            truncation=True,
            max_length=args.max_prompt_tokens,
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
            )
        records = auditor.audit_topk_records(
            outputs.past_key_values,
            start_idx=0,
            length=input_ids.shape[1],
            source=args.source,
            layer_idx=args.layer,
            top_k=args.top_k,
            position_ids=position_ids,
            head_reduction=args.head_reduction,
            kv_alpha=args.kv_alpha,
        )[0]
        gold_ids = input_ids[0].tolist()
        if len(records) != len(gold_ids):
            raise RuntimeError(
                f"Reconstruction length {len(records)} != prompt length {len(gold_ids)} "
                f"for sample {sample_id}"
            )
        for gold_id, record in zip(gold_ids, records):
            compact = compact_reconstruction_record(
                record,
                sample_id=sample_id,
                dataset_index=dataset_index,
                gold_token_id=gold_id,
                gold_token=tokenizer.decode([gold_id]),
            )
            metrics.update(compact)
            append_jsonl(token_path, compact)

        # Do not retain per-token records, cache tensors, or model outputs across
        # samples.  Engine pseudo-inverses and normalized prototypes are the only
        # intentional reusable tensors.
        del records, outputs, input_ids, attention_mask, position_ids, encoded

    summary = metrics.summary()
    summary.update(
        {
            "split": split,
            "sample_manifest": str(Path(args.sample_manifest).resolve()),
            "model_path": str(Path(model_path).resolve()),
            "git_commit": git_commit(str(ROOT)),
            "evaluation_scope": "prompt_prefill_cache",
            "ground_truth_definition": "tokenizer input_ids for the fixed prompt manifest",
            "max_prompt_tokens": int(args.max_prompt_tokens),
            "smoke_only": bool(args.smoke_only),
            "token_records_file": token_path.name,
        }
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
