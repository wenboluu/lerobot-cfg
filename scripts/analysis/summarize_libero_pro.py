#!/usr/bin/env python
"""Aggregate vla-evaluation-harness LIBERO-Pro shard JSONs into per-axis success
rates.

Usage:
  python scripts/analysis/summarize_libero_pro.py outputs/eval/libero_pro
  python scripts/analysis/summarize_libero_pro.py outputs/eval/libero_pro/cot20k_learned_scale
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

AXES = ["lan", "object", "swap", "task"]


def aggregate(d: Path) -> dict[str, tuple[int, int]]:
    by = defaultdict(lambda: [0, 0])
    for f in sorted(d.glob("*.json")):
        try:
            j = json.loads(f.read_text())
        except Exception:
            continue
        suite = j.get("config", {}).get("params", {}).get("suite", "")
        axis = suite.split("_")[-1] if suite else "?"
        for t in j.get("tasks", []):
            for ep in t.get("episodes", []):
                by[axis][0] += 1
                if ep.get("metrics", {}).get("success"):
                    by[axis][1] += 1
    return {k: tuple(v) for k, v in by.items()}


def fmt_row(label: str, by: dict[str, tuple[int, int]]) -> str:
    cells = []
    tot_n, tot_s = 0, 0
    for ax in AXES:
        n, s = by.get(ax, (0, 0))
        cells.append(f"{(s / n * 100):>7.1f}%" if n else "      —")
        tot_n += n
        tot_s += s
    avg = f"{(tot_s / tot_n * 100):>7.1f}%" if tot_n else "      —"
    return f"  {label:<14} " + " ".join(cells) + f"  {avg}  ({tot_n} eps)"


def summarize(root: Path) -> None:
    suites = ["spatial", "object", "goal", "10"]
    groups = sorted([p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")])
    leaf_pattern_groups = [g for g in groups if any((g / f"libero_{s}").is_dir() for s in suites)]
    leaf_only = root if any((root / f"libero_{s}").is_dir() for s in suites) else None

    if leaf_only is not None:
        print(f"== {root.name} ==")
        print("  suite          " + " ".join(f"{a:>8}" for a in AXES) + "      avg")
        for s in suites:
            d = root / f"libero_{s}"
            if d.is_dir():
                print(fmt_row(f"libero_{s}", aggregate(d)))
        return

    for g in leaf_pattern_groups:
        print(f"== {g.name} ==")
        print("  suite          " + " ".join(f"{a:>8}" for a in AXES) + "      avg")
        for s in suites:
            d = g / f"libero_{s}"
            if d.is_dir():
                print(fmt_row(f"libero_{s}", aggregate(d)))
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    summarize(args.root)
