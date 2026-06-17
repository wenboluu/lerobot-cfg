#!/usr/bin/env python3
"""Generate yz_heatmap_resume.yaml — only the (dy, dz) cells that have
< 12 episodes on at least one side (with-state or no-state) from the
previous dual-heatmap run (job 9456369).

Scans the existing per-policy results dirs to determine the missing set,
then emits the same benchmark format as the original generator but only
for the missing cells × 4 suites.

Idempotent: overwrites the output yaml each run.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

RESULTS_ROOT = Path("/scratch/wl2707/research/robotics/vla-evaluation-harness/results")
SLUGS = (
    "pi0_with_state_yz_heatmap_step020000",
    "pi0_nostate_yz_heatmap_step020000",
)
OUT = Path(
    "/scratch/wl2707/research/robotics/vla-evaluation-harness/configs/"
    "yz_heatmap_resume.yaml"
)
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
EXPECTED_EPS_PER_CELL = 12  # 4 suites × 3 eps


def linspace(lo: float, hi: float, n: int) -> list[float]:
    step = (hi - lo) / (n - 1)
    return [round(lo + step * i, 4) for i in range(n)]


def slug(v: float) -> str:
    s = f"{round(v, 4):.4f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
        if "." not in s:
            s = s + "p0"
        else:
            s = s.replace(".", "p")
    return s.replace("-", "m")


def ep_per_cell(slug_dir_name: str) -> dict[tuple[str, str], int]:
    d = RESULTS_ROOT / slug_dir_name / "yz_heatmap"
    ep: dict[tuple[str, str], int] = defaultdict(int)
    if not d.exists():
        return ep
    for f in d.glob("yz_*_shard*of3.json"):
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        p = data.get("benchmark", "").split("_")
        if len(p) < 5:
            continue
        key = (p[1][2:], p[2][2:])  # dy, dz slug
        for t in data.get("tasks", []):
            ep[key] += len(t.get("episodes", []))
    return ep


def main() -> None:
    dy_vals = [round(v, 4) for v in linspace(-0.2, 0.2, 10)]
    dz_vals = [round(v, 4) for v in linspace(0.0, 0.225, 10)]

    counts_per_side = {s: ep_per_cell(s) for s in SLUGS}

    missing: list[tuple[float, float]] = []
    for dy in dy_vals:
        for dz in dz_vals:
            key = (slug(dy), slug(dz))
            needs = any(
                counts_per_side[s].get(key, 0) < EXPECTED_EPS_PER_CELL
                for s in SLUGS
            )
            if needs:
                missing.append((dy, dz))

    header = (
        "# yz heatmap RESUME: only cells with <12 eps on either side from\n"
        "# the prior dual-heatmap run (job 9456369). Same benchmark format,\n"
        "# 4 LIBERO suites × task0 × 3 ep per cell.\n"
        "#\n"
        f"# Missing cells: {len(missing)}\n"
        "# Total benchmark entries: missing × 4 suites\n"
        'server:\n'
        '  url: "ws://localhost:8000"\n'
        'output_dir: "./results"\n'
        "benchmarks:\n"
    )

    bench_module = (
        "vla_eval.benchmarks.libero.base_perturb_benchmark:"
        "LIBEROBasePerturbBenchmark"
    )

    out_lines = [header]
    n_entries = 0
    for dy, dz in missing:
        dy_s = slug(dy)
        dz_s = slug(dz)
        for suite in SUITES:
            name = f"yz_dy{dy_s}_dz{dz_s}_{suite}"
            block = (
                f'  - benchmark: "{bench_module}"\n'
                f"    name: {name}\n"
                f"    mode: sync\n"
                f"    episodes_per_task: 3\n"
                f"    max_tasks: 1\n"
                f"    params:\n"
                f"      suite: {suite}\n"
                f"      seed: 7\n"
                f"      num_steps_wait: 10\n"
                f"      base_dx: 0.0\n"
                f"      base_dy: {dy}\n"
                f"      base_dz: {dz}\n"
                f"      shift_body: robot0_link0\n"
            )
            out_lines.append(block)
            n_entries += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(out_lines))
    print(
        f"[gen] wrote {OUT}  missing_cells={len(missing)}  entries={n_entries}"
    )


if __name__ == "__main__":
    main()
