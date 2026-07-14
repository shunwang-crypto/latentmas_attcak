#!/usr/bin/env python3
"""Small GSM8K prefill-cache inversion smoke test.

This intentionally tests prompt KV with batch size 1 before latent cache
position metadata is wired through the full multi-agent pipeline.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attacks.auditor import LatentAuditor
from data import load_gsm8k


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--source", choices=["key", "value", "kv"], default="value")
    parser.add_argument(
        "--head-reduction",
        choices=["auto", "concat", "mean"],
        default="auto",
        help="auto uses concat; mean remains available as a Key ablation",
    )
    parser.add_argument(
        "--kv-alpha",
        type=float,
        default=0.5,
        help="Value weight in score fusion: alpha*V + (1-alpha)*K",
    )
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-prompt-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0.0 <= args.kv_alpha <= 1.0:
        parser.error("--kv-alpha must be in [0, 1]")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="eager",
    ).to(device).eval()
    auditor = LatentAuditor(SimpleNamespace(model=model, tokenizer=tokenizer))

    rows = []
    total = top1 = top5 = 0
    dataset = load_gsm8k(split="test")
    for sample_idx, sample in enumerate(dataset):
        if sample_idx >= args.samples:
            break
        prompt = sample["question"]
        encoded = tokenizer(
            prompt,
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
            head_reduction=None if args.head_reduction == "auto" else args.head_reduction,
            kv_alpha=args.kv_alpha,
        )[0]
        gold_ids = input_ids[0].tolist()
        for gold_id, record in zip(gold_ids, records):
            record["sample_index"] = sample_idx
            record["gold_token_id"] = int(gold_id)
            record["gold_token"] = tokenizer.decode([gold_id])
            record["top1_correct"] = bool(record["token_ids"][0] == gold_id)
            record["top5_correct"] = bool(gold_id in record["token_ids"])
            rows.append(record)
            total += 1
            top1 += int(record["top1_correct"])
            top5 += int(record["top5_correct"])
        print(
            json.dumps(
                {
                    "sample": sample_idx,
                    "tokens": len(records),
                    "source": args.source,
                    "layer": args.layer,
                    "head_reduction": args.head_reduction,
                    "kv_alpha": args.kv_alpha if args.source == "kv" else None,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    summary = {
        "model": args.model,
        "samples": min(args.samples, sample_idx + 1 if 'sample_idx' in locals() else 0),
        "source": args.source,
        "layer": args.layer,
        "head_reduction": args.head_reduction,
        "kv_alpha": args.kv_alpha if args.source == "kv" else None,
        "tokens": total,
        "top1_accuracy": top1 / total if total else 0.0,
        "top5_accuracy": top5 / total if total else 0.0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        args.output.with_suffix(".summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
