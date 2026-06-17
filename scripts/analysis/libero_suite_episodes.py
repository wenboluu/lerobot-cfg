"""Print the episode-index list for a single Libero suite.

The `HuggingFaceVLA/libero` dataset contains all 4 Libero suites concatenated.
Episodes are split contiguously by task_index:
  libero_10       task_idx 0-9    episodes   0-378
  libero_goal     task_idx 10-19  episodes 379-806
  libero_object   task_idx 20-29  episodes 807-1260
  libero_spatial  task_idx 30-39  episodes 1261-1692

Usage:
  python scripts/analysis/libero_suite_episodes.py object
    → [807, 808, ..., 1260]

  # Plug into lerobot-train:
  lerobot-train \\
      --dataset.repo_id=HuggingFaceVLA/libero \\
      --dataset.episodes="$(python scripts/analysis/libero_suite_episodes.py object)" \\
      ...
"""
import sys

SUITE_RANGES = {
    "libero_10":      (0, 379),       # compound multi-step tasks
    "libero_goal":    (379, 807),     # single-goal scene tasks
    "libero_object":  (807, 1261),    # pick-and-place with different objects (language following)
    "libero_spatial": (1261, 1693),   # pick black bowl with spatial references
}


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        print(f"Available suites: {list(SUITE_RANGES)}", file=sys.stderr)
        sys.exit(1)

    # Accept 1+ suite names; combine their episode ranges into a single sorted list.
    eps: list[int] = []
    for raw in sys.argv[1:]:
        suite = raw if raw.startswith("libero_") else f"libero_{raw}"
        if suite not in SUITE_RANGES:
            print(f"Unknown suite: {suite}. Available: {list(SUITE_RANGES)}", file=sys.stderr)
            sys.exit(1)
        start, end = SUITE_RANGES[suite]
        eps.extend(range(start, end))
    print(sorted(set(eps)))


if __name__ == "__main__":
    main()
