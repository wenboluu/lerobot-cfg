"""Tally success rate from libero-pro per-shard JSON files."""
import json, glob
from collections import defaultdict
from pathlib import Path

root = Path("/scratch/wl2707/research/robotics/vla-evaluation-harness/results")
groups = defaultdict(list)
for f in sorted(root.glob("*_shard*of16.json")):
    name = f.name.split("_shard")[0]
    groups[name].append(f)

print(f"{'benchmark':<24}{'succ/total':>14}{'rate':>10}")
print("-" * 48)
overall_s = overall_t = 0
for name, files in groups.items():
    succ = total = 0
    for f in files:
        d = json.load(f.open())
        for t in d.get("tasks", []):
            for e in t.get("episodes", []):
                total += 1
                if e.get("metrics", {}).get("success"):
                    succ += 1
    rate = succ / total if total else 0
    print(f"{name:<24}{f'{succ}/{total}':>14}{rate*100:>9.1f}%")
    overall_s += succ
    overall_t += total
print("-" * 48)
print(f"{'OVERALL':<24}{f'{overall_s}/{overall_t}':>14}{overall_s/overall_t*100 if overall_t else 0:>9.1f}%")
