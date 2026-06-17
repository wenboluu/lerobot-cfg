"""Inspect one libero-pro shard JSON to see what tasks ran."""
import json
import sys
from pathlib import Path

f = Path(sys.argv[1])
d = json.load(f.open())
print(f"benchmark: {d.get('benchmark')} name: {d.get('name', '?')}")
print(f"params: {d.get('config', {}).get('params')}")
print("tasks:")
for t in d["tasks"][:6]:
    eps = t["episodes"]
    succ = sum(e["metrics"]["success"] for e in eps)
    avg = t.get("avg_steps", 0)
    name = t["task"][:90]
    print(f"  [{len(eps)} ep, succ={succ}, avg_steps={avg:.0f}] {name}")
