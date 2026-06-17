"""Renumber episode_index in a pre-built libero subset so that values are
contiguous 0..N-1 (matching the patched meta/info.json total_episodes).

Needed because LeRobotDataset._check_cached_episodes_sufficient compares
hf_dataset.unique("episode_index") against range(total_episodes); if the
original subset parquets kept old indices (e.g. 807..1692) but meta says
total_episodes=886, the check fails → falls back to HF (which 404s).

This script rewrites the 32 data parquets in place (follows symlinks to
write new files) and rebuilds meta/episodes/*.parquet to have:
  - 886 rows (sorted by new episode_index)
  - contiguous episode_index 0..885
  - dataset_from_index / dataset_to_index recomputed to be contiguous
Stats columns stay per-episode (unchanged).

Meta info.json is untouched (already patched by build_libero_subset.py).

Usage:
  python scripts/analysis/renumber_libero_subset.py \
      /scratch/wl2707/.cache/huggingface/lerobot/HuggingFaceVLA/libero-spatial-object
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr); sys.exit(1)
    root = Path(sys.argv[1]).resolve()
    assert (root / "meta" / "episodes").is_dir(), f"no meta/episodes under {root}"

    # Read existing meta/episodes/*.parquet. Episodes are expected to be the
    # FULL original list (e.g. 1693 rows).
    eps_paths = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    meta_tbl = pq.read_table(eps_paths[0])
    print(f"meta/episodes: {meta_tbl.num_rows} rows, cols={len(meta_tbl.schema.names)}")

    # Scan data parquets to learn which episode_index values are actually
    # present on disk (i.e. the subset we've kept).
    data_paths = sorted((root / "data").glob("*/*.parquet"))
    print(f"data parquets: {len(data_paths)}")
    kept_episodes = set()
    for p in data_paths:
        col = pq.read_table(p, columns=["episode_index"])
        for v in col["episode_index"].to_pylist():
            kept_episodes.add(int(v))
    kept_episodes_sorted = sorted(kept_episodes)
    print(f"unique episode indices on disk: {len(kept_episodes_sorted)}")
    print(f"  range [{kept_episodes_sorted[0]}, {kept_episodes_sorted[-1]}]")

    # Map old → new episode_index (0..N-1 in sorted order)
    remap = {old: new for new, old in enumerate(kept_episodes_sorted)}

    # ------------------------------------------------------------------
    # 1) Rewrite data parquets (follow symlinks → write new files)
    for p in data_paths:
        tbl = pq.read_table(p)
        old_eps = tbl["episode_index"].to_numpy()
        new_eps = pa.array([remap[int(v)] for v in old_eps], type=tbl.schema.field("episode_index").type)
        # Replace the column
        idx = tbl.schema.get_field_index("episode_index")
        tbl = tbl.set_column(idx, tbl.schema.field("episode_index"), new_eps)

        # If p is a symlink, unlink it; write new file at the real path.
        target = str(p)
        if p.is_symlink():
            real = p.resolve()
            p.unlink()  # remove symlink
        pq.write_table(tbl, target)
    print(f"rewrote {len(data_paths)} data parquets (episode_index remapped)")

    # ------------------------------------------------------------------
    # 2) Rebuild meta/episodes parquet with only the 886 kept rows, sorted
    #    by new episode_index, with recomputed dataset_from/to_index.
    # Filter meta_tbl rows where episode_index ∈ kept
    mask = pc.is_in(meta_tbl["episode_index"], value_set=pa.array(kept_episodes_sorted))
    sub = meta_tbl.filter(mask)
    # Sort by original episode_index (== sorted order of kept_episodes)
    sort_idx = pc.sort_indices(sub, sort_keys=[("episode_index", "ascending")])
    sub = sub.take(sort_idx)
    assert sub.num_rows == len(kept_episodes_sorted), (sub.num_rows, len(kept_episodes_sorted))

    # Remap episode_index 0..N-1
    new_eps_col = pa.array(list(range(sub.num_rows)), type=sub.schema.field("episode_index").type)
    idx = sub.schema.get_field_index("episode_index")
    sub = sub.set_column(idx, sub.schema.field("episode_index"), new_eps_col)

    # Recompute dataset_from_index / dataset_to_index to be contiguous
    lens = sub["length"].to_numpy()
    cum = [0]
    for L in lens:
        cum.append(cum[-1] + int(L))
    from_idx = pa.array(cum[:-1], type=sub.schema.field("dataset_from_index").type)
    to_idx = pa.array(cum[1:], type=sub.schema.field("dataset_to_index").type)
    for col_name, new_col in [("dataset_from_index", from_idx), ("dataset_to_index", to_idx)]:
        i = sub.schema.get_field_index(col_name)
        sub = sub.set_column(i, sub.schema.field(col_name), new_col)

    out_path = eps_paths[0]
    # If symlink, unlink then write
    if out_path.is_symlink():
        out_path.unlink()
    pq.write_table(sub, str(out_path))
    print(f"rewrote meta/episodes: {sub.num_rows} rows, episode_index 0..{sub.num_rows-1}")
    print(f"  total frames (sum of lengths): {int(lens.sum())}")


if __name__ == "__main__":
    main()
