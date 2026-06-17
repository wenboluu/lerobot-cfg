"""Build a disk-side subset of HuggingFaceVLA/libero (v3.0) covering only the
spatial + object suites, so lerobot-train can load it with memory-mapped
`Dataset.from_parquet` (no `--dataset.episodes` filter path = no giant
`to_table` materialisation).

Layout produced at SUBSET_ROOT:
  data/chunk-XXX/file-YYY.parquet     -> symlink to the ORIGINAL parquets
                                          (32/69 files selected)
  videos/<video_key>/chunk-XXX/
        file-YYY.mp4                   -> same set of (chunk, file) indices
  meta/                                  -> fully copied from source, with
                                            info.json total_* updated to
                                            reflect the subset.

Assumption: episodes within a (chunk, file) are contiguous, so selecting the
files that intersect {spatial, object} ep indices is sufficient — we never
have to split a file.

Usage:
  python scripts/analysis/build_libero_subset.py \
      --src-repo HuggingFaceVLA/libero \
      --suites spatial object \
      --subset-name libero-spatial-object
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq


SUITE_EPISODE_RANGES = {
    "libero_10":      (0, 379),
    "libero_goal":    (379, 807),
    "libero_object":  (807, 1261),
    "libero_spatial": (1261, 1693),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-repo", default="HuggingFaceVLA/libero")
    ap.add_argument("--suites", nargs="+", required=True,
                    help="suite names (e.g. spatial object) — 'libero_' prefix optional")
    ap.add_argument("--subset-name", required=True,
                    help="name for the subset repo dir under HF_LEROBOT_HOME/<src-org>/")
    ap.add_argument("--hf-root", default="/scratch/wl2707/.cache/huggingface/lerobot")
    args = ap.parse_args()

    # Resolve suite → episode index range
    needed_eps: set[int] = set()
    for raw in args.suites:
        key = raw if raw.startswith("libero_") else f"libero_{raw}"
        if key not in SUITE_EPISODE_RANGES:
            print(f"unknown suite: {raw}", file=sys.stderr); sys.exit(1)
        start, end = SUITE_EPISODE_RANGES[key]
        needed_eps.update(range(start, end))

    hf_root = Path(args.hf_root)
    src_root = hf_root / args.src_repo
    assert src_root.exists(), f"source not found: {src_root}"

    src_org = args.src_repo.split("/")[0]
    dst_root = hf_root / src_org / args.subset_name
    print(f"src: {src_root}\ndst: {dst_root}")

    # Read meta/episodes to find (data/chunk_index, data/file_index) for each episode.
    eps_paths = sorted((src_root / "meta" / "episodes").glob("*/*.parquet"))
    assert eps_paths, "no meta/episodes parquet found"
    eps_tbl = pq.read_table(eps_paths[0],
                            columns=["episode_index", "data/chunk_index", "data/file_index", "length"])
    ep_idx = eps_tbl["episode_index"].to_numpy().flatten()
    ci = eps_tbl["data/chunk_index"].to_numpy().flatten()
    fi = eps_tbl["data/file_index"].to_numpy().flatten()
    lens = eps_tbl["length"].to_numpy().flatten()

    needed_data_pairs: set[tuple[int, int]] = set()
    total_kept_frames = 0
    total_kept_eps = 0
    for e, c, f, L in zip(ep_idx, ci, fi, lens):
        if int(e) in needed_eps:
            needed_data_pairs.add((int(c), int(f)))
            total_kept_frames += int(L)
            total_kept_eps += 1
    print(f"needed episodes: {total_kept_eps} / 1693  (frames {total_kept_frames})")
    print(f"needed data (chunk,file) pairs: {len(needed_data_pairs)}")

    # ------------------------------------------------------------
    # Build destination.
    if dst_root.exists():
        print(f"[info] removing existing {dst_root}")
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True)

    # Symlink data parquets
    for c, f in sorted(needed_data_pairs):
        src = src_root / "data" / f"chunk-{c:03d}" / f"file-{f:03d}.parquet"
        dst = dst_root / "data" / f"chunk-{c:03d}" / f"file-{f:03d}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)
    n_data = sum(1 for _ in (dst_root / "data").rglob("*.parquet"))
    print(f"linked {n_data} data parquets")

    # Symlink videos for every video_key (discover from src dir).
    vid_src_root = src_root / "videos"
    n_vids = 0
    if vid_src_root.exists():
        for video_key_dir in vid_src_root.iterdir():
            if not video_key_dir.is_dir(): continue
            for c, f in sorted(needed_data_pairs):
                src = video_key_dir / f"chunk-{c:03d}" / f"file-{f:03d}.mp4"
                if not src.exists():
                    continue
                dst = dst_root / "videos" / video_key_dir.name / f"chunk-{c:03d}" / f"file-{f:03d}.mp4"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src)
                n_vids += 1
    print(f"linked {n_vids} videos")

    # Copy meta/ wholesale so episodes / stats / tasks stay intact.
    # LeRobotDataset will load all 32 parquets and iterate only those frames;
    # episode_index entries in the data reference original ids and meta still
    # resolves their video paths correctly.
    shutil.copytree(src_root / "meta", dst_root / "meta", symlinks=False)

    # Patch info.json so reporting / len() semantics are honest.
    info_path = dst_root / "meta" / "info.json"
    info = json.load(open(info_path))
    info["total_episodes"] = total_kept_eps
    info["total_frames"] = total_kept_frames
    # Adjust splits range ("train": "0:1693" → "0:<N>")
    splits = info.get("splits", {})
    for k in splits:
        splits[k] = f"0:{total_kept_eps}"
    info["splits"] = splits
    json.dump(info, open(info_path, "w"), indent=2)
    print("patched meta/info.json (total_episodes, total_frames, splits)")

    print(f"\nDone. Dataset root: {dst_root}")
    print(f"Use --dataset.repo_id={src_org}/{args.subset_name} --dataset.root={dst_root}")


if __name__ == "__main__":
    main()
