"""Fast quantile-stats augmentation for v3 LeRobot datasets.

The stock `augment_dataset_quantile_stats` loads all episodes through the
LeRobotDataset (including video decoding), which is sequential and takes
>24h for 14k-episode datasets. PI0.5 only uses QUANTILES normalization on
STATE and ACTION — both small numeric columns. This script reads those
columns directly from the data parquets, computes q01/q10/q50/q90/q99,
and updates meta/stats.json in-place.

Pipeline (before running, confirm this matches intent):
  1. Read the v3 data parquets under <dataset>/data/chunk-*/file-*.parquet,
     pulling ONLY `observation.state` and `action` columns (skip videos entirely).
  2. Concatenate across all files → two arrays of shape [N_frames, D_state]
     and [N_frames, D_action].
  3. For each dim compute the 5 quantiles; attach to existing stats['observation.state']
     and stats['action'] alongside min/max/mean/std (don't overwrite those).
  4. Write back to meta/stats.json (backup original first).

Usage:
  python scripts/analysis/quantile_stats_fast.py \
      /scratch/wl2707/.cache/huggingface/lerobot/Sylvest/libero_plus_lerobot
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


QUANTILES = [0.01, 0.10, 0.50, 0.90, 0.99]
QUANTILE_KEYS = ["q01", "q10", "q50", "q90", "q99"]
NUMERIC_FEATURES = ["action", "observation.state"]


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    root = Path(sys.argv[1])
    assert (root / "meta" / "stats.json").exists(), f"no meta/stats.json under {root}"

    data_dir = root / "data"
    parquets = sorted(data_dir.glob("chunk-*/*.parquet"))
    assert parquets, f"no parquets under {data_dir}"
    print(f"Found {len(parquets)} data parquet files under {data_dir}")

    # Stream each parquet, collect float32 chunks in a list; concatenate ONCE
    # per feature at the end. state is 8 dim × 4 B, action 7 dim × 4 B → 2.24M
    # rows ≈ 72 MB + 63 MB. np.quantile needs the full array to sort; in-memory
    # is fine at this size (well under 64 GB box RAM). The kill-by-137 we saw
    # last time was from list-of-lists `to_pylist()` + np.stack() doing a giant
    # Python conversion inside each file; use to_numpy(zero_copy_only=False)
    # and avoid .to_pylist(). Also drop dtype cast until the final quantile.
    chunks = {k: [] for k in NUMERIC_FEATURES}
    total_rows = 0
    for p in parquets:
        tbl = pq.read_table(p, columns=NUMERIC_FEATURES)
        for k in NUMERIC_FEATURES:
            # Each cell is a fixed-length list → ListArray. Convert to 2D np.
            col = tbl[k].combine_chunks()
            # col.values is a FlatArray of all floats across all rows.
            values = col.values.to_numpy(zero_copy_only=False).astype(np.float32)
            dim = len(col[0])  # elements per row
            arr = values.reshape(-1, dim)
            chunks[k].append(arr)
        total_rows += tbl.num_rows
        print(f"  read {p.name}: {tbl.num_rows} rows → running total {total_rows}")

    # Load existing stats; back up.
    stats_path = root / "meta" / "stats.json"
    backup = stats_path.with_suffix(".json.bak")
    if not backup.exists():
        shutil.copy(stats_path, backup)
        print(f"backed up → {backup.name}")
    stats = json.load(open(stats_path))

    for feat in NUMERIC_FEATURES:
        arr = np.concatenate(chunks[feat], axis=0)
        print(f"\n{feat}: shape {arr.shape} dtype {arr.dtype}  (~{arr.nbytes/1e6:.1f} MB)")
        qvals = np.quantile(arr, QUANTILES, axis=0)
        for qk, qv in zip(QUANTILE_KEYS, qvals):
            stats[feat][qk] = qv.astype(np.float32).tolist()
        print(f"  added {QUANTILE_KEYS} to stats['{feat}']")
        print(f"  q01: {stats[feat]['q01']}")
        print(f"  q99: {stats[feat]['q99']}")

    json.dump(stats, open(stats_path, "w"), indent=2)
    print(f"\nWrote updated {stats_path}")


if __name__ == "__main__":
    main()
