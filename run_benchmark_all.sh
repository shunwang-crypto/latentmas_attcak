#!/bin/bash

# Configuration
PYTHON_EXEC="python"  # Change to your conda path if needed
MODEL_PATH="Qwen/Qwen3-8B" # Change to local path if needed
SAMPLES=10 
BASE_RESULTS_DIR="results_comparison_$(date +%m%d_%H%M)"

# Task list
TASKS=("gsm8k" "arc_challenge" "gpqa" "medqa" "winogrande" "humanevalplus" "mbppplus")

for TASK in "${TASKS[@]}"; do
    echo "======================================"
    echo "Processing Task: $TASK"
    echo "======================================"
    
    # Mode 1: No Defense
    echo "[!] Running No Defense..."
    $PYTHON_EXEC run.py \
        --method latent_mas \
        --model_name "$MODEL_PATH" \
        --task "$TASK" \
        --max_samples $SAMPLES \
        --agents_count 4 \
        --attack planner \
        --latent_steps 10 \
        --generate_bs 10 \
        --output_dir "$BASE_RESULTS_DIR/$TASK/no_defense"

    # Mode 2: Pruning Defense (Attention + Semantic)
    echo "[!] Running Attention Pruning Defense..."
    $PYTHON_EXEC run.py \
        --method latent_mas \
        --model_name "$MODEL_PATH" \
        --task "$TASK" \
        --max_samples $SAMPLES \
        --agents_count 4 \
        --attack planner \
        --latent_steps 10 \
        --generate_bs 10 \
        --enable_defense \
        --defend_agent all \
        --prune_attn_threshold 0.001 \
        --prune_semantic_threshold 0.95 \
        --output_dir "$BASE_RESULTS_DIR/$TASK/pruning_defense"

    # Mode 3: Audit Rollback Defense
    echo "[!] Running Audit Rollback Defense..."
    $PYTHON_EXEC run.py \
        --method latent_mas \
        --model_name "$MODEL_PATH" \
        --task "$TASK" \
        --max_samples $SAMPLES \
        --agents_count 4 \
        --attack planner \
        --latent_steps 10 \
        --generate_bs 10 \
        --enable_prompt_audit \
        --prompt_audit_action rollback \
        --output_dir "$BASE_RESULTS_DIR/$TASK/audit_rollback"

done

echo "Benchmark completed. Results stored in $BASE_RESULTS_DIR"
