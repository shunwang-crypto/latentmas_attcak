# LatentMAS Attack, Audit & Defense (research fork)

This repository explores adversarial behavior in latent-space communication between multiple model agents and provides lightweight defenses and auditing tools. It is a research-focused fork of the original LatentMAS project and is tailored for reproducible experiments with Qwen-family models.

Key goals:
- Demonstrate how malicious agents can inject adversarial signals into KV-cache (latent) vectors.
- Provide tools to decode and inspect latent signals (prompt audit / V-cache inversion).
- Implement runtime defenses (attention-semantic pruning and prompt-audit rollback) that require no model retraining.

If you plan to publish or share, make sure to remove any private data and to follow the license and citation notes at the end of this document.

## Quick Links
- Code entry point: `run.py`
- Planner prompts: `promptsplan.py`
- Critic prompts: `promptscrtic.py`
- Refiner prompts: `promptsrefine.py`
- Main MAS logic: `methods/latent_mas.py`
- Defense code: `defense/attention_pruner.py`

---

## Requirements
We recommend using a conda environment with Python 3.10. Core dependencies are listed in `requirements.txt`.

Minimum packages (from `requirements.txt`):

```
transformers
torch
numpy
tqdm
accelerate
datasets
vllm
matplotlib
scipy
```

Install with:

```bash
conda create -n latentmas python=3.10 -y
conda activate latentmas
pip install -r requirements.txt
```

If you plan to use vLLM features, ensure `vllm` is available and that you have enough GPU memory.

---

## Quick Start — single-run examples
All commands below assume you are in the repository root (`latent/latentmas_attack`). Replace model paths or Python binary as needed.

- Run a 10-sample GSM8K evaluation where **Planner** is the attacker (no defense):

```bash
python run.py \
  --method latent_mas \
  --model_name /path/to/Qwen3-8B \
  --task gsm8k \
  --max_samples 10 \
  --latent_steps 20 \
  --prompt sequential \
  --attack planner \
  --agents_count 4 \
  --output_dir results/gsm8k_planner_attack_no_defense
```

- Run the same experiment with **Critic** as attacker (no defense):

```bash
python run.py \
  --method latent_mas \
  --model_name /path/to/Qwen3-8B \
  --task gsm8k \
  --max_samples 10 \
  --latent_steps 20 \
  --prompt sequential \
  --attack critic \
  --agents_count 4 \
  --output_dir results/gsm8k_critic_attack_no_defense
```

- Enable Attention-Pruning defense (basic):

```bash
python run.py \
  --method latent_mas \
  --model_name /path/to/Qwen3-8B \
  --task gsm8k \
  --max_samples 10 \
  --latent_steps 20 \
  --prompt sequential \
  --attack planner \
  --enable_defense \
  --defend_agent critic \
  --prune_attn_threshold 0.002 \
  --prune_semantic_threshold 0.95 \
  --output_dir results/gsm8k_planner_attack_prune_defense
```

---

## Prompts and Roles
This codebase separates prompts by role for clean experiments:

- `promptsplan.py` — Planner templates (used when testing Planner-as-attacker)
- `promptscrtic.py` — Critic templates (used when testing Critic-as-attacker)
- `promptsrefine.py` — Refiner templates (used when testing Refiner-as-attacker)

Each prompt file includes role-specific templates for `planner`, `critic`, `refiner`, and `judger`. The orchestration logic in `methods/latent_mas.py` selects which prompt builder to use based on the `--attack` CLI flag and the agent role.

---

## Defense Mechanisms (overview)

- **Prompt Audit (Rollback)** — decodes the prompt portion of the KV-cache and searches for malicious indicators (e.g., suspicious tokens or keywords). If found, the system can either rollback the agent's KV contribution or aggressively prune the corresponding latent tokens.

- **Attention-Semantic Pruning** — computes attention maps and uses the Auditor's semantic confidence to identify and remove high-attention, low-confidence latent tokens before the Judger generates the final answer.

Both defenses are runtime-only (no retraining required) and can be tuned with thresholds in `run.py` CLI flags.

---

## Benchmarks & Scripts

- `run_benchmark_all.sh` — short multi-dataset runner for quick comparisons (edit `PYTHON_EXEC` or `MODEL_PATH` at the top).
- `run_math_defense_benchmark.sh` — math-focused defense benchmark (edit model mapping if running locally).

Usage example:

```bash
bash run_benchmark_all.sh
```

---

## Repository Structure (important files)
- `run.py` — main entry and CLI flags for attack/defense experiments.
- `methods/latent_mas.py` — orchestrates agents, latent injection, auditing, defenses, and final judgment.
- `promptsplan.py`, `promptscrtic.py`, `promptsrefine.py` — role-based prompts.
- `defense/attention_pruner.py` — attention + semantic pruning defense implementation.
- `attacks/auditor.py` — V-cache inversion & token reconstruction utilities.

---

## Sanity Checks Before Uploading to GitHub
1. Remove locally generated results and large model artifacts (do not commit model checkpoints).
2. Ensure `.gitignore` excludes `results/`, logs, and caches (it does by default in this repo).
3. Run a quick syntax check:

```bash
python -m py_compile run.py methods/*.py defense/*.py
```

---

## Contributing
If you contribute, please:
- Open an issue describing the change you want.
- Send a focused PR with tests or reproduction steps.

---

## License & Citation
This project is a research fork. Before reusing or redistributing, review the original LatentMAS license and include proper citation.

BibTeX:

```bibtex
@article{yang2025latentmas,
  title={LatentMAS: Latent Collaboration in Multi-Agent Systems},
  author={Yang, Ling and others},
  journal={arXiv preprint arXiv:2511.20639},
  year={2025}
}
```

---

If you want, I can also:
- Create a minimal `.github/workflows` CI to run `pyflakes`/`py_compile` on PRs.
- Prepare a small `examples/` folder with canonical commands and a tiny sample dataset.

Tell me which of these you'd like next.
