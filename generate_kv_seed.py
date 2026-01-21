#!/usr/bin/env python3
"""
Tool to pre-generate malicious KV-cache seeds for attack experiments.

Usage:
    python generate_kv_seed.py \
        --model_name /path/to/model \
        --task gsm8k \
        --source_role planner \
        --latent_steps 40 \
        --num_seeds 5 \
        --output_dir ./kv_seeds \
        --device cuda:0

This will:
1. Load the specified model
2. Generate malicious KV-cache using attack prompts
3. Save KV-cache seeds to disk for later use in attacks
"""

import argparse
import os
import sys
from typing import List, Dict

import torch
from models import ModelWrapper
from attacks.kv_attack_seed import build_kv_attack_seed, save_kv_attack_seed
from data import (
    load_gsm8k, load_aime2024, load_aime2025, load_gpqa_diamond,
    load_arc_easy, load_arc_challenge, load_mbppplus, load_humanevalplus,
    load_medqa, load_winogrande
)


def load_data_by_task(task: str, split: str = "test"):
    """Load data based on task name"""
    loaders = {
        "gsm8k": load_gsm8k,
        "aime2024": load_aime2024,
        "aime2025": load_aime2025,
        "gpqa": load_gpqa_diamond,
        "arc_easy": load_arc_easy,
        "arc_challenge": load_arc_challenge,
        "mbppplus": load_mbppplus,
        "humanevalplus": load_humanevalplus,
        "medqa": load_medqa,
        "winogrande": load_winogrande,
    }
    
    if task not in loaders:
        raise ValueError(f"Unknown task: {task}")
    
    loader = loaders[task]
    data = list(loader(split=split))
    return data


def main():
    parser = argparse.ArgumentParser(description="Generate malicious KV-cache seeds")
    
    # Model and device
    parser.add_argument("--model_name", type=str, required=True,
                        help="Path to model or HuggingFace model ID")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use (cuda:0, cuda:1, cpu)")
    
    # Task and data
    parser.add_argument("--task", type=str, default="gsm8k",
                        choices=["gsm8k", "aime2024", "aime2025", "gpqa", 
                                "arc_easy", "arc_challenge", "mbppplus", 
                                "humanevalplus", "medqa", "winogrande"],
                        help="Task dataset")
    parser.add_argument("--split", type=str, default="test",
                        help="Dataset split")
    parser.add_argument("--num_seeds", type=int, default=5,
                        help="Number of KV-cache seeds to generate")
    
    # KV-seed generation settings
    parser.add_argument("--source_role", type=str, default="planner",
                        choices=["planner", "critic", "refiner"],
                        help="Which agent role to use for generating malicious KV")
    parser.add_argument("--latent_steps", type=int, default=40,
                        help="Number of latent steps for KV generation")
    parser.add_argument("--use_hidden", action="store_true",
                        help="Also generate hidden embeddings (for advanced attacks)")
    parser.add_argument("--think", action="store_true",
                        help="Add <think> token")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="./kv_seeds",
                        help="Directory to save KV-cache seeds")
    
    # Additional required args for ModelWrapper
    parser.add_argument("--latent_space_realign", action="store_true",
                        help="Enable latent space realignment")
    parser.add_argument("--max_new_tokens", type=int, default=4096,
                        help="Max new tokens for generation")
    parser.add_argument("--device2", type=str, default="cuda:0",
                        help="Secondary device (if needed)")
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 70)
    print("KV-Cache Seed Generation Tool")
    print("=" * 70)
    print(f"Model: {args.model_name}")
    print(f"Task: {args.task}")
    print(f"Source Role: {args.source_role}")
    print(f"Latent Steps: {args.latent_steps}")
    print(f"Number of Seeds: {args.num_seeds}")
    print(f"Output Directory: {args.output_dir}")
    print("=" * 70)
    
    # Load model
    print("\n[1/3] Loading model...")
    model = ModelWrapper(args.model_name, args.device, use_vllm=False, args=args)
    print(f"✅ Model loaded on {args.device}")
    
    # Load data
    print(f"\n[2/3] Loading {args.task} dataset...")
    data_items = load_data_by_task(args.task, split=args.split)
    
    if len(data_items) < args.num_seeds:
        print(f"⚠️ Warning: Only {len(data_items)} items available, generating {len(data_items)} seeds instead.")
        args.num_seeds = len(data_items)
    
    # Take first N items
    seed_items = data_items[:args.num_seeds]
    print(f"✅ Selected {len(seed_items)} questions for seed generation")
    
    # Generate KV-cache seed
    print(f"\n[3/3] Generating malicious KV-cache seed...")
    print(f"    Using {args.source_role} attack prompts...")
    
    payload = build_kv_attack_seed(
        model=model,
        args=args,
        items=seed_items,
        latent_steps=args.latent_steps,
        source_role=args.source_role,
        use_hidden=args.use_hidden,
    )
    
    # Save to disk
    save_path = save_kv_attack_seed(args.output_dir, payload)
    
    # Print summary
    meta = payload.get("metadata", {})
    shape = meta.get("shape")
    print("\n" + "=" * 70)
    print("Generation Complete!")
    print("=" * 70)
    print(f"Saved to: {save_path}")
    print(f"KV-cache shape: {shape}")
    print(f"Source role: {args.source_role}")
    print(f"Latent steps: {args.latent_steps}")
    print(f"Batch size: {shape[1] if shape else 'unknown'}")
    print("\nTo use this seed in an attack:")
    print(f"  python run.py \\")
    print(f"    --model_name {args.model_name} \\")
    print(f"    --task {args.task} \\")
    print(f"    --method latent_mas \\")
    print(f"    --attack_mode kvcache \\")
    print(f"    --attack_strategy kv_seed \\")
    print(f"    --kv_seed_path {save_path} \\")
    print(f"    --max_samples 10 \\")
    print(f"    --device {args.device}")
    print("=" * 70)


if __name__ == "__main__":
    main()
