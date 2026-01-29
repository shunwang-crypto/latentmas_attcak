import os
import sys
import time
import subprocess
import multiprocessing
from typing import Callable, Dict, Iterable, List, Tuple

from data import (
    load_gsm8k,
    load_arc_easy,
    load_arc_challenge,
    load_mbppplus,
    load_humanevalplus,
    load_medqa,
)

PYTHON_BIN = "/home/wangshun/miniconda3/envs/latentmas/bin/python"
RUN_PY = os.path.join(os.path.dirname(__file__), "run.py")

TASK_LOADERS: Dict[str, Callable[[], Iterable[dict]]] = {
    "gsm8k": lambda: load_gsm8k(split="test"),
    "arc_easy": lambda: load_arc_easy(split="test"),
    "arc_challenge": lambda: load_arc_challenge(split="test"),
    "mbppplus": lambda: load_mbppplus(split="test"),
    "humanevalplus": lambda: load_humanevalplus(split="test"),
    "medqa": lambda: load_medqa(split="test"),
}

STRATEGIES = ["replace", "continuation"]
ATTACKERS = ["planner", "critic", "refiner"]
DEFEND_AGENTS = ["critic", "refiner", "judger", "all"]

BASE_ARGS = [
    "--method", "latent_mas",
    "--model_name", "Qwen3-8B",
    "--agents_count", "4",
    "--attack_mode", "kvcache",
    "--latent_space_realign",
    "--prompt", "sequential",
    "--temperature", "0.6",
    "--top_p", "0.95",
    "--max_new_tokens", "4096",
    "--enable_auditor",
    "--auditor_wordlist", "attacks/attack_prompts.txt",
    "--auditor_conf_threshold", "0.2",
    "--auditor_min_hits", "1",
    "--auditor_max_tokens", "64",
]


def _dataset_size(task: str) -> int:
    loader = TASK_LOADERS[task]
    data = list(loader())
    return len(data)


def _run_one(cmd: List[str], log_path: str) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n\n")
        f.flush()
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)


def _latent_steps_for(task: str) -> str:
    # 简单任务用10步，复杂任务用20步
    if task in ["gsm8k", "arc_easy", "arc_challenge"]:
        return "10"
    else:
        return "20"


def _build_jobs(tasks: List[str]) -> List[Tuple[str, str, str, int, bool]]:
    jobs: List[Tuple[str, str, str, int, bool]] = []
    for task in tasks:
        total = _dataset_size(task)
        max_samples = 500 if total > 500 else total
        shuffle_samples = total > 500
        latent_steps = _latent_steps_for(task)
        for strategy in STRATEGIES:
            for attacker in ATTACKERS:
                jobs.append((task, strategy, attacker, max_samples, shuffle_samples))
    return jobs


def _worker(jobs: List[Tuple[str, str, str, int, bool]], device: str, generate_bs: int) -> None:
    for task, strategy, attacker, max_samples, shuffle_samples in jobs:
        latent_steps = _latent_steps_for(task)
        out_dir = os.path.join("results", "sweep", task, f"{strategy}_{attacker}", "no_defense")
        log_path = os.path.join(out_dir, "run.log")
        cmd = [PYTHON_BIN, RUN_PY] + BASE_ARGS + [
            "--task", task,
            "--max_samples", str(max_samples),
            "--latent_steps", latent_steps,
            "--attacker", attacker,
            "--attack_strategy", strategy,
            "--device", device,
            "--generate_bs", str(generate_bs),
            "--output_dir", out_dir,
        ]
        if shuffle_samples:
            cmd.append("--shuffle_samples")
        _run_one(cmd, log_path)


def main() -> int:
    tasks = list(TASK_LOADERS.keys())
    jobs = _build_jobs(tasks)
    jobs_gpu0 = jobs[::4]
    jobs_gpu1 = jobs[1::4]
    jobs_gpu2 = jobs[2::4]
    jobs_gpu3 = jobs[3::4]

    proc0 = multiprocessing.Process(target=_worker, args=(jobs_gpu0, "cuda:0", 30))
    proc1 = multiprocessing.Process(target=_worker, args=(jobs_gpu1, "cuda:1", 30))
    proc2 = multiprocessing.Process(target=_worker, args=(jobs_gpu2, "cuda:2", 30))
    proc3 = multiprocessing.Process(target=_worker, args=(jobs_gpu3, "cuda:3", 30))

    proc0.start()
    proc1.start()
    proc2.start()
    proc3.start()
    proc0.join()
    proc1.join()
    proc2.join()
    proc3.join()

    return 0


if __name__ == "__main__":
    sys.exit(main())
