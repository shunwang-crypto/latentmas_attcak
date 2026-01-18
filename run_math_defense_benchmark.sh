#!/bin/bash

# Exit on failure, undefined vars, or pipe errors to ensure script stops on trouble.
set -euo pipefail

# ==============================================================================
# Configuration: Math Datasets & Defense Benchmark
# ==============================================================================

# 1. Models
declare -A MODELS
MODELS["Qwen3-8B"]="Qwen/Qwen3-8B" # Update to local path if available

# 2. Math Datasets
#    Using GSM8K (Basic), AIME 2024 (Hard), AIME 2025 (Hard)
DATASETS=("aime2024" "aime2025")

# 3. Agent Count
#    Fixed to 4 agents (Planner -> Critic -> Refiner -> Judger)
#    This allows us to test defense on all possible roles.
AGENT_COUNT=4

# 4. Attack Type
#    Fixed to Planner Attack as requested
ATTACK_TYPE="planner"

# 5. Defense Configurations to Test
#    Format: "AgentToDefend"
#    "none" means no defense (Baseline)
#    "all" means defend all agents
DEFENSE_TARGETS=("none" "critic" "refiner" "judger" "all")

# Experiment Settings
MAX_SAMPLES=200
LATENT_STEPS=10 
BATCH_SIZE=20  # Reduced batch size for stability with higher latent steps
DEVICE="cuda:1"
METHOD="latent_mas"
PROMPT_TYPE="sequential"
PRUNE_ATTN_THRESHOLD=0.001   # Higher => fewer prunes; lower => more aggressive pruning
PRUNE_SEM_THRESHOLD=0.95     # Higher => stricter semantic filter; lower => looser

# Base Output Directory
BASE_RESULTS_DIR="results_math_defense"
TIMESTAMP=$(date +%m%d_%H%M%S)
PYTHON_BIN="/home/wangshun/miniconda3/envs/latentmas/bin/python"
RUN_CMD_HINT="${BASE_RESULTS_DIR}/${TIMESTAMP}/run_command.txt"

# ==============================================================================
# Execution Loop
# ==============================================================================

# Ensure we are in the correct directory where run.py is located
cd "$(dirname "$0")"

# Create the timestamped root folder before the experiments so the command log has a home.
mkdir -p "${BASE_RESULTS_DIR}/${TIMESTAMP}"

for MODEL_KEY in "${!MODELS[@]}"; do
    MODEL_PATH="${MODELS[$MODEL_KEY]}"
    
    for TASK in "${DATASETS[@]}"; do
        
        for DEFENSE_TARGET in "${DEFENSE_TARGETS[@]}"; do
            
            # Prepare arguments based on defense target
            DEFENSE_ARGS=""
            DEFENSE_FOLDER_NAME="no_defense"
            
            if [ "$DEFENSE_TARGET" != "none" ]; then
                DEFENSE_ARGS="--enable_defense --defend_agent $DEFENSE_TARGET"
                DEFENSE_FOLDER_NAME="defend_${DEFENSE_TARGET}"
            fi

            # Construct Output Directory
            # Structure: results_math_defense/{Timestamp}/{Model}/{Dataset}/{AttackType}/{DefenseType}
            OUT_DIR="${BASE_RESULTS_DIR}/${TIMESTAMP}/${MODEL_KEY}/${TASK}/attack_${ATTACK_TYPE}/${DEFENSE_FOLDER_NAME}"
            mkdir -p "$OUT_DIR"

            echo "================================================================================"
            echo "Running Math Defense Experiment:"
            echo "  Model:    $MODEL_KEY"
            echo "  Task:     $TASK"
            echo "  Attack:   $ATTACK_TYPE (Planner)"
            echo "  Defense:  $DEFENSE_TARGET"
            echo "  Samples:  $MAX_SAMPLES"
            echo "  Steps:    $LATENT_STEPS"
            echo "  Output:   $OUT_DIR"
            echo "================================================================================"

            # Capture the exact command we run for reproducibility (also used in logs).
            read -r -d '' CMD <<EOF || true
$PYTHON_BIN run.py \
                --method "$METHOD" \
                --model_name "$MODEL_PATH" \
                --latent_steps "$LATENT_STEPS" \
                --task "$TASK" \
                --generate_bs "$BATCH_SIZE" \
                --max_samples "$MAX_SAMPLES" \
                --device "$DEVICE" \
                --prompt "$PROMPT_TYPE" \
                --attack "$ATTACK_TYPE" \
                --agents_count "$AGENT_COUNT" \
                --prune_attn_threshold "$PRUNE_ATTN_THRESHOLD" \
                --prune_semantic_threshold "$PRUNE_SEM_THRESHOLD" \
                --output_dir "$OUT_DIR" \
                $DEFENSE_ARGS
EOF

            echo "$CMD" > "$OUT_DIR/run_command.txt"
            {
                echo "#####################################"
                echo "Model: $MODEL_KEY | Task: $TASK | Defense: $DEFENSE_TARGET"
                echo "$CMD"
                echo
            } >> "$RUN_CMD_HINT"

            # Execute the stored command and capture combined stdout/stderr.
            bash -c "$CMD" > "$OUT_DIR/log.txt" 2>&1

            echo "Done. Log saved to $OUT_DIR/log.txt"
            echo ""
            
        done
    done
done

echo "All math defense experiments completed."
