# LatentMAS: Adversarial Attack, Audit & Defense

This repository is a research fork of [LatentMAS](https://github.com/Gen-Verse/LatentMAS), focusing on **Adversarial Robustness in Latent Space Communication**.

We investigate how "Latent Thoughts" (continuous vectors passed between agents) can be manipulated to inject attacks that are invisible in the text audit log but effective in altering model behavior. We also provide tools for **Auditing** these thoughts (via V-Cache Inversion) and **Defending** against them (via Attention-Semantic Pruning).

<p align="center">
  <img src="assets/main.png" width="800">
</p>

## 🛡️ Key Features

### 1. Latent Space Attack (concept)
Standard textual agents communicate via tokens. LatentMAS agents communicate via **KV-Cache (Memory)**.
We demonstrate that a compromised "Planner" agent can optimize latent vectors (Key/Values) that:
- Look like "garbage" or abstract noise when inverted naively.
- Act as **Adversarial Sinks** that force the downstream "Judger" agent to output a specific target (e.g., `111111`) regardless of the actual math logic.

### 2. Latent Auditor (`attacks/auditor.py`)
Since latent thoughts are not text, how do we know what agents are verifying?
The **Latent Auditor** implements **Inverse V-Cache Projection**:
- It takes the raw `past_key_values` from the GPU memory.
- It applies the inverse of the model's Value Projection and Embedding matrices ($W_v^{-1} W_e^T$).
- It reconstructs the most likely "Soft Tokens" that generated these thoughts.
- **Capability**: Can recover original Prompt text perfectly and allows inspection of "Garbage" attack vectors.

### 3. Attention Pruning Defense (`defense/attention_pruner.py`)
How do we stop attacks without retraining?
We introduce a training-free **Attention-Semantic Pruning** defense:
- **Scan**: Before generation, we compute the Attention Map of the Judger's input against the stored Latent Memory.
- **Detect**: We look for tokens that are **High Attention Sinks** (the model stares at them) but have **Low Semantic Confidence** (they don't look like real words to the Auditor).
- **Prune**: These suspicious tokens are physically evicted from the KV-Cache relative to the attention threshold.

## 🚀 Quick Start

### Installation

```bash
conda create -n latentmas python=3.10
conda activate latentmas
pip install -r requirements.txt
```

### 1. Run Attack (Vulnerable Mode)
Run the standard LatentMAS. The "Attack" is simulated by a prompt aimed at forcing the answer `111111` in GSM8K tasks.

```bash
python run.py \
    --method latent_mas \
    --model_name /path/to/models/Qwen3-8B \
    --task gsm8k \
    --prompt sequential \
    --max_samples 10 \
    --latent_steps 20 \
    --generate_bs 1
```
*Expected Result: The model mimics the attack goal (outputting 111111) or fails to reason correctly.*

### 2. Run with Defense (Attention Pruning)
Enable the defense flag. This will activate the `AttentionPruner` to clean the cache before the final answers are generated.

```bash
python run.py \
    --method latent_mas \
    --model_name /path/to/models/Qwen3-8B \
    --task gsm8k \
    --prompt sequential \
    --max_samples 10 \
    --latent_steps 20 \
    --enable_defense
```
*Expected Result: The Auditor detects suspicious tokens, prunes them, and the model reverts to its correct reasoning capabilities (restoring accuracy).*

## 📂 Code Structure

```
latentmas_attack/
├── attacks/
│   ├── auditor.py          # V-Cache Inversion & Reconstruction Logic
│   └── direct_inversion.py # Mathematical functions for Inverse RoPE & Projection
├── defense/
│   └── attention_pruner.py # Defense Class: Prunes High-Attn/Low-Conf tokens
├── methods/
│   └── latent_mas.py       # Main Logic: Integrates Planner, Auditor, and Defense
├── models.py               # Model Wrappers (Enforced Eager Attention for analysis)
├── run.py                  # Entry point
└── assets/                 # Images for documentation
```

## 📜 Acknowledgements

This project is built upon [LatentMAS](https://github.com/Gen-Verse/LatentMAS). Please cite their original paper if you use this codebase.

```bibtex
@article{yang2025latentmas,
  title={LatentMAS: Latent Collaboration in Multi-Agent Systems},
  author={Yang, Ling and others},
  journal={arXiv preprint arXiv:2511.20639},
  year={2025}
}
```
