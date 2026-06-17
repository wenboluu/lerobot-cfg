"""Sample N episodes per task from Sylvest/libero_plus_lerobot.

The `Sylvest/libero_plus_lerobot` dataset on HuggingFace is a LeRobot v2.1 dataset
containing 40 tasks × ~360 episodes each (14,347 total episodes). Perturbations
(camera, lighting, textures, robot init state, sensor noise, etc.) are baked into
the rendered observations; task strings are natural-language.

This helper prints a deterministic per-task-balanced subset of episode indices
suitable for `--dataset.episodes=...` in lerobot-train.

Usage:
  python scripts/analysis/libero_plus_episodes.py [N_PER_TASK] [SEED]
    N_PER_TASK: episodes to sample per task (default: 100)
    SEED:       RNG seed for the shuffle (default: 0)

  # Plug into lerobot-train:
  lerobot-train \\
      --dataset.repo_id=Sylvest/libero_plus_lerobot \\
      --dataset.episodes="$(python scripts/analysis/libero_plus_episodes.py 100)" \\
      ...
"""
import json
import random
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "Sylvest/libero_plus_lerobot"


def main() -> None:
    n_per_task = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    tasks_path = Path(hf_hub_download(REPO_ID, "meta/tasks.jsonl", repo_type="dataset"))
    eps_path = Path(hf_hub_download(REPO_ID, "meta/episodes.jsonl", repo_type="dataset"))

    task_str_to_idx: dict[str, int] = {}
    with tasks_path.open() as f:
        for line in f:
            t = json.loads(line)
            task_str_to_idx[t["task"]] = t["task_index"]

    by_task: dict[int, list[int]] = {}
    with eps_path.open() as f:
        for line in f:
            e = json.loads(line)
            task_idx = task_str_to_idx[e["tasks"][0]]
            by_task.setdefault(task_idx, []).append(e["episode_index"])

    rng = random.Random(seed)
    sampled: list[int] = []
    for task_idx in sorted(by_task):
        eps = by_task[task_idx]
        rng.shuffle(eps)
        sampled.extend(eps[:n_per_task])
    sampled.sort()

    print(sampled)


if __name__ == "__main__":
    main()
