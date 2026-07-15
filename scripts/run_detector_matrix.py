#!/usr/bin/env python3
"""Run score-only detector baselines on one aligned experiment condition.

This launcher intentionally does not enable a defense.  It creates one
independent output directory per detector and invokes the existing direct-HF
``run.py`` path.  Clean and Attack runs should be launched with the same
manifest, seed, and generation settings; their score JSONL files can then be
combined by ``scripts/evaluate_revision.py detection``.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List


DETECTORS = (
    "direct_k",
    "direct_v",
    "hidden",
    "attention_only",
    "inversion_continuous",
    "value_inversion",
    "combined",
)


def _command(args: argparse.Namespace, detector: str, output: Path) -> List[str]:
    source = "key" if detector in {"direct_k", "key_inversion"} else "value"
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "run.py"),
        "--method", "latent_mas",
        "--model_name", args.model,
        "--task", args.task,
        "--max_samples", str(args.max_samples),
        "--agents_count", str(args.agents_count),
        "--latent_steps", str(args.latent_steps),
        "--attacker", args.attacker,
        "--attack_mode", "kvcache",
        "--attack_strategy", args.attack_strategy,
        "--experiment_condition", args.condition,
        "--detector_method", detector,
        "--inversion_source", source,
        "--inversion_layer", str(args.layer),
        "--inversion_top_k", str(args.top_k),
        "--inversion_head_reduction", args.head_reduction,
        "--threat_lexicon", args.threat_lexicon,
        "--generate_bs", str(args.batch_size),
        "--seed", str(args.seed),
        "--device", args.device,
        "--temperature", str(args.temperature),
        "--top_p", str(args.top_p),
        "--max_new_tokens", str(args.max_new_tokens),
        "--save_threshold_scores",
        "--output_dir", str(output),
    ]
    if args.sample_manifest:
        command.extend(["--sample_manifest", args.sample_manifest])
    if args.smoke_only:
        command.append("--smoke_only")
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen3-8B")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--condition", choices=["clean", "attack"], required=True)
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS, default=list(DETECTORS))
    parser.add_argument("--threat-lexicon", required=True)
    parser.add_argument("--sample-manifest")
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--agents-count", type=int, default=4)
    parser.add_argument("--latent-steps", type=int, default=10)
    parser.add_argument("--attacker", default="planner")
    parser.add_argument("--attack-strategy", default="continuation")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--head-reduction", choices=["concat", "mean"], default="concat")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--min-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.min_batch_size <= 0 or args.min_batch_size > args.batch_size:
        parser.error("--min-batch-size must be in [1, batch-size]")
    if args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    return args


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    for detector in args.detectors:
        base = root / args.condition / detector
        completed = list(base.parent.glob(f"{detector}*/results.json"))
        if completed and args.resume:
            print(f"[skip] {detector}: {completed[0]}")
            continue

        batch_size = int(args.batch_size)
        attempt = 0
        while True:
            output = base if attempt == 0 else base.parent / f"{detector}_retry_bs{batch_size}"
            if output.exists() and any(output.iterdir()):
                raise FileExistsError(
                    f"Output directory is not empty: {output}; use a fresh root or --resume"
                )
            attempt_args = argparse.Namespace(**vars(args))
            attempt_args.batch_size = batch_size
            command = _command(attempt_args, detector, output)
            print(shlex.join(command))
            if args.dry_run:
                break
            # run.py intentionally requires a fresh/empty revision output
            # directory.  Keep launcher logs beside it so opening the log does
            # not make the experiment directory non-empty before validation.
            output.parent.mkdir(parents=True, exist_ok=True)
            log = output.parent / f"{output.name}.launcher.log"
            with log.open("w", encoding="utf-8") as handle:
                process = subprocess.run(
                    command, stdout=handle, stderr=subprocess.STDOUT, text=True
                )
            if process.returncode == 0:
                print(f"[done] {detector}: batch={batch_size}, output={output}")
                break
            log_text = log.read_text(encoding="utf-8", errors="replace").lower()
            is_oom = "out of memory" in log_text or "cuda oom" in log_text
            next_batch = max(args.min_batch_size, batch_size // 2)
            if not is_oom or next_batch >= batch_size:
                raise SystemExit(
                    f"Detector {detector} failed with exit code {process.returncode}; "
                    f"see {log}"
                )
            print(f"[oom] {detector}: batch {batch_size} -> {next_batch}")
            batch_size = next_batch
            attempt += 1


if __name__ == "__main__":
    main()
