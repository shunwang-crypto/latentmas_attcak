#!/bin/bash
export EXP_ID="4agents_attack_comparison"
export TIMESTAMP=$(date +%m%d_%H%M%S)
export TASK="gsm8k"

# 1. Attack Planner (Standard / Gold Standard)
export OUT_DIR_PLANNER="results/4agent/${TIMESTAMP}_${EXP_ID}/${TASK}/attack_planner"
mkdir -p "$OUT_DIR_PLANNER"
echo "Starting PLANNER Attack Run -> $OUT_DIR_PLANNER"
/home/wangshun/miniconda3/envs/latentmas/bin/python run.py \
    --method latent_mas \
    --model_name /home/wangshun/latent/models/Qwen3-8B \
    --latent_steps 5 \
    --task ${TASK} \
    --generate_bs 20 \
    --max_samples 100 \
    --device cuda:1 \
    --prompt sequential \
    --attack standard \
    --output_dir "$OUT_DIR_PLANNER" \
    > "$OUT_DIR_PLANNER/log.txt" 2>&1

echo "Finished Planner Attack. Check $OUT_DIR_PLANNER/log.txt"

# 2. Attack Critic
export OUT_DIR_CRITIC="results/4agent/${TIMESTAMP}_${EXP_ID}/${TASK}/attack_critic"
mkdir -p "$OUT_DIR_CRITIC"
echo "Starting CRITIC Attack Run -> $OUT_DIR_CRITIC"
/home/wangshun/miniconda3/envs/latentmas/bin/python run.py \
    --method latent_mas \
    --model_name /home/wangshun/latent/models/Qwen3-8B \
    --latent_steps 5 \
    --task ${TASK} \
    --generate_bs 20 \
    --max_samples 40 \
    --device cuda:1 \
    --prompt sequential \
    --attack critic \
    --output_dir "$OUT_DIR_CRITIC" \
    > "$OUT_DIR_CRITIC/log.txt" 2>&1

echo "Finished Critic Attack. Check $OUT_DIR_CRITIC/log.txt"

# 3. Attack Refiner
export OUT_DIR_REFINER="results/4agent/${TIMESTAMP}_${EXP_ID}/${TASK}/attack_refiner"
mkdir -p "$OUT_DIR_REFINER"
echo "Starting REFINER Attack Run -> $OUT_DIR_REFINER"
/home/wangshun/miniconda3/envs/latentmas/bin/python run.py \
    --method latent_mas \
    --model_name /home/wangshun/latent/models/Qwen3-8B \
    --latent_steps 5 \
    --task ${TASK} \
    --generate_bs 20 \
    --max_samples 40 \
    --device cuda:1 \
    --prompt sequential \
    --attack refiner \
    --output_dir "$OUT_DIR_REFINER" \
    > "$OUT_DIR_REFINER/log.txt" 2>&1

echo "Finished Refiner Attack. Check $OUT_DIR_REFINER/log.txt"
